"""Synthetic USART emitter for development and CI testing.

.. warning::
    **Development / testing tool only.**  ``MockTelemetryEmitter`` generates
    physically plausible *fake* packets and writes them to a virtual serial
    port pair (POSIX ``pty``).  It must **never** be used to represent real
    battery measurements in an actual experiment or product demo.

Usage::

    emitter = MockTelemetryEmitter(seed=42)
    emitter.start()

    with SerialTelemetryReader(emitter.slave_name) as reader:
        for _ in range(30):
            pkt = reader.read_packet()
            ...

    emitter.stop()

Or without threading (single packet, for unit tests)::

    emitter = MockTelemetryEmitter(seed=0)
    packet = emitter.emit_one()
    emitter.stop()
"""

from __future__ import annotations

import fcntl
import math
import os
import random
import threading
import time

from riabms_host.ingestion.packet_schema import TelemetryPacket
from riabms_host.ingestion.serial_reader import _xor_checksum
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

_NUM_CELLS = 3
_SOC_DRAIN_PER_PACKET = 0.05  # % per packet per cell (10 Hz → ~33 min to drain)


# ---------------------------------------------------------------------------
# Per-cell physical state machine
# ---------------------------------------------------------------------------


class _CellState:
    """Tracks simulated physical state for one cell."""

    def __init__(self, cell_id: int) -> None:
        self.cell_id = cell_id
        self.soc: float = 100.0
        self.cycle_count: int = 0
        self._tick: int = 0

    def advance(self, t_ms: int, rng: random.Random) -> TelemetryPacket:
        """Advance simulation by one packet interval and return the packet."""
        self._tick += 1
        self.soc = max(0.0, self.soc - _SOC_DRAIN_PER_PACKET)
        if self.soc == 0.0:
            self.soc = 100.0
            self.cycle_count = min(self.cycle_count + 1, 65535)

        soc_frac = self.soc / 100.0
        phase_offset = self.cell_id * 2.094  # 2π/3 — cells phase-separated

        voltage = 3.0 + 1.2 * (soc_frac ** 0.4) + rng.gauss(0, 0.002)
        voltage = round(max(2.5, min(4.2, voltage)), 5)

        current = -1.0 + rng.gauss(0, 0.01)
        current = round(max(-5.0, min(5.0, current)), 5)

        temperature = 25.0 + 5.0 * (1.0 - soc_frac) + rng.gauss(0, 0.1)
        temperature = round(max(-20.0, min(80.0, temperature)), 4)

        imp_mag = (
            0.100
            + 0.020 * math.sin(self._tick / 100.0 + phase_offset)
            + rng.gauss(0, 0.001)
        )
        imp_mag = round(max(0.0, min(2.0, imp_mag)), 6)

        imp_phase = (
            -10.0
            + 2.0 * math.sin(self._tick / 50.0 + phase_offset)
            + rng.gauss(0, 0.1)
        )
        imp_phase = round(max(-90.0, min(90.0, imp_phase)), 4)

        soc_rounded = round(self.soc, 4)

        # Compute the XOR checksum matching the wire representation so that
        # the returned packet's checksum field is consistent with what will
        # be written to the pty.
        field_strs = [
            str(t_ms),
            str(self.cell_id),
            str(imp_mag),
            str(imp_phase),
            str(voltage),
            str(current),
            str(temperature),
            str(soc_rounded),
            str(self.cycle_count),
        ]
        checksum = _xor_checksum(",".join(field_strs))

        return TelemetryPacket(
            timestamp=t_ms,
            cell_id=self.cell_id,
            impedance_magnitude_ohm=imp_mag,
            impedance_phase_deg=imp_phase,
            voltage_v=voltage,
            current_a=current,
            temperature_c=temperature,
            soc_percent=soc_rounded,
            cycle_count=self.cycle_count,
            checksum=checksum,
        )


# ---------------------------------------------------------------------------
# Wire serialisation
# ---------------------------------------------------------------------------


def _packet_to_line(packet: TelemetryPacket) -> bytes:
    """Serialise *packet* to an ASCII CSV wire frame with \\r\\n terminator.

    The checksum is re-derived from the field string representations
    rather than taken from ``packet.checksum``, so the output is always
    consistent with how the STM32 firmware computes it.
    """
    fields = [
        str(packet.timestamp),
        str(packet.cell_id),
        str(packet.impedance_magnitude_ohm),
        str(packet.impedance_phase_deg),
        str(packet.voltage_v),
        str(packet.current_a),
        str(packet.temperature_c),
        str(packet.soc_percent),
        str(packet.cycle_count),
    ]
    data_str = ",".join(fields)
    checksum = _xor_checksum(data_str)
    return f"{data_str},{checksum}\r\n".encode("ascii")


# ---------------------------------------------------------------------------
# MockTelemetryEmitter
# ---------------------------------------------------------------------------


class MockTelemetryEmitter:
    """Generates fake TelemetryPackets and writes them to a virtual pty.

    The ``slave_name`` attribute exposes the pty slave device path, which
    can be passed directly to :class:`~riabms_host.ingestion.serial_reader.SerialTelemetryReader`
    or ``serial.Serial``.

    This class is POSIX-only (macOS / Linux).  On Windows, use ``com0com``
    to create a virtual COM pair and pass a ``MockTelemetryEmitter`` subclass
    that writes via ``pyserial`` to the first port of the pair.

    Args:
        interval_s: Seconds between packets per cell.  Default 0.1 s = 10 Hz.
        seed: RNG seed for reproducible noise in tests; ``None`` = random.
    """

    def __init__(self, interval_s: float = 0.1, seed: int | None = None) -> None:
        master_fd, slave_fd = os.openpty()
        self.slave_name: str = os.ttyname(slave_fd)
        os.close(slave_fd)  # reader opens the slave by path; emitter keeps master
        # Non-blocking writes: if the pty buffer fills (no reader on slave side),
        # writes raise BlockingIOError instead of hanging forever.
        flags = fcntl.fcntl(master_fd, fcntl.F_GETFL)
        fcntl.fcntl(master_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        self._master_fd = master_fd
        self._interval_s = interval_s
        self._rng = random.Random(seed)
        self._cells = [_CellState(i) for i in range(_NUM_CELLS)]
        self._t_ms: int = 0
        self._cell_idx: int = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Single-packet emit (synchronous, no threading required)
    # ------------------------------------------------------------------

    def emit_one(self) -> TelemetryPacket:
        """Emit one packet to the pty and return it.

        Advances the cell round-robin: successive calls cycle through cells
        0 → 1 → 2 → 0 → …

        The returned packet's ``checksum`` field matches what is written to
        the wire, so parsing the line back through
        :func:`~riabms_host.ingestion.serial_reader._parse_line` will
        succeed.
        """
        cell = self._cells[self._cell_idx]
        packet = cell.advance(self._t_ms, self._rng)
        line = _packet_to_line(packet)
        try:
            os.write(self._master_fd, line)
        except BlockingIOError:
            pass  # pty buffer full (no reader) — discard frame, never block
        except OSError as exc:
            logger.warning("MockTelemetryEmitter: pty write failed: %s", exc)

        self._cell_idx = (self._cell_idx + 1) % _NUM_CELLS
        if self._cell_idx == 0:
            self._t_ms += round(self._interval_s * 1000 * _NUM_CELLS)

        return packet

    # ------------------------------------------------------------------
    # Background thread
    # ------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self.emit_one()
            time.sleep(self._interval_s)

    def start(self) -> None:
        """Start the background emission thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="mock-emitter")
        self._thread.start()
        logger.info("MockTelemetryEmitter started — slave pty: %s", self.slave_name)

    def stop(self) -> None:
        """Stop the emission thread and release the master pty fd."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            os.close(self._master_fd)
        except OSError:
            pass
        logger.info("MockTelemetryEmitter stopped")
