"""USART serial reader for STM32 telemetry frames.

Wire format (config/packet_spec.yaml):
  - ASCII CSV, fields in index order 0–9, terminated with \\r\\n
  - Checksum: XOR of all raw ASCII bytes in the comma-joined field 0–8 string
  - Baud rate: 115200

The module exposes:
  ``_parse_line``  — pure function, testable without hardware
  ``SerialTelemetryReader`` — wraps pyserial, context-manager compatible
"""

from __future__ import annotations

import threading
from typing import Callable

import serial
from pydantic import ValidationError

from riabms_host.ingestion.packet_schema import TelemetryPacket
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

_FIELD_COUNT = 10


# ---------------------------------------------------------------------------
# Checksum and parsing helpers
# ---------------------------------------------------------------------------


def _xor_checksum(data_str: str) -> int:
    """XOR of every raw ASCII byte in *data_str*."""
    result = 0
    for b in data_str.encode("ascii"):
        result ^= b
    return result


def _parse_line(line: str) -> TelemetryPacket | None:
    """Parse one stripped ASCII CSV line into a :class:`TelemetryPacket`.

    Returns ``None`` (and logs a WARNING) on any of:
    - wrong number of comma-separated fields
    - non-parseable checksum field
    - checksum mismatch
    - non-numeric data field
    - field value outside physical validator range

    Never raises — a single corrupted frame must not kill the ingestion loop.
    """
    parts = line.split(",")
    if len(parts) != _FIELD_COUNT:
        logger.warning(
            "Malformed frame: expected %d comma-separated fields, got %d — %r",
            _FIELD_COUNT,
            len(parts),
            line,
        )
        return None

    # Checksum verification
    data_str = ",".join(parts[:9])
    try:
        tx_checksum = int(parts[9])
    except ValueError:
        logger.warning(
            "Malformed checksum field %r in frame — %r",
            parts[9],
            line,
        )
        return None

    computed = _xor_checksum(data_str)
    if computed != tx_checksum:
        logger.warning(
            "Checksum mismatch: computed 0x%02x, received 0x%02x — frame discarded",
            computed,
            tx_checksum,
        )
        return None

    # Field parsing and Pydantic validation
    try:
        packet = TelemetryPacket(
            timestamp=int(parts[0]),
            cell_id=int(parts[1]),
            impedance_magnitude_ohm=float(parts[2]),
            impedance_phase_deg=float(parts[3]),
            voltage_v=float(parts[4]),
            current_a=float(parts[5]),
            temperature_c=float(parts[6]),
            soc_percent=float(parts[7]),
            cycle_count=int(parts[8]),
            checksum=tx_checksum,
        )
    except (ValueError, ValidationError) as exc:
        logger.warning("Failed to construct TelemetryPacket: %s", exc)
        return None

    return packet


# ---------------------------------------------------------------------------
# SerialTelemetryReader
# ---------------------------------------------------------------------------


class SerialTelemetryReader:
    """Reads ASCII-CSV telemetry frames from a USART serial port.

    Designed to be used as a context manager::

        with SerialTelemetryReader("/dev/ttyUSB0") as reader:
            for _ in range(100):
                pkt = reader.read_packet()
                if pkt:
                    process(pkt)

    Or driven from a dedicated thread via :meth:`stream`::

        reader = SerialTelemetryReader("/dev/ttyUSB0")
        t = threading.Thread(target=reader.stream, args=(callback,), daemon=True)
        t.start()
        ...
        reader.stop()

    Args:
        port: Serial device path (e.g. ``"/dev/ttyUSB0"`` or
            ``"COM3"`` on Windows).
        baud_rate: Must match the STM32 firmware build flag (default 115200).
        timeout: Per-read timeout in seconds; controls how quickly
            :meth:`stream` can react to a ``stop()`` call.
    """

    def __init__(
        self,
        port: str,
        baud_rate: int = 115200,
        timeout: float = 1.0,
    ) -> None:
        self._port_name = port
        self._baud_rate = baud_rate
        self._timeout = timeout
        self._serial: serial.Serial | None = None
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> SerialTelemetryReader:
        self._serial = serial.Serial(
            self._port_name,
            baudrate=self._baud_rate,
            timeout=self._timeout,
        )
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the serial port if open."""
        if self._serial is not None and self._serial.is_open:
            self._serial.close()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def read_packet(self) -> TelemetryPacket | None:
        """Read one frame from the serial port.

        Returns a validated :class:`TelemetryPacket` on success, or ``None``
        on timeout, checksum mismatch, or malformed frame.  Never raises.
        """
        if self._serial is None or not self._serial.is_open:
            logger.warning("read_packet called but serial port is not open")
            return None

        try:
            raw = self._serial.readline()
        except serial.SerialException as exc:
            logger.warning("Serial read error: %s", exc)
            return None

        line = raw.decode("ascii", errors="replace").strip()
        if not line:
            return None  # read timeout — no data, not an error

        return _parse_line(line)

    def stream(self, callback: Callable[[TelemetryPacket], None]) -> None:
        """Blocking read loop; call :meth:`stop` from another thread to exit.

        Designed to run in its own thread so the Streamlit dashboard
        remains responsive::

            t = threading.Thread(target=reader.stream, args=(on_packet,), daemon=True)
            t.start()

        Args:
            callback: Invoked with each successfully parsed packet.
        """
        self._stop_event.clear()
        while not self._stop_event.is_set():
            packet = self.read_packet()
            if packet is not None:
                callback(packet)

    def stop(self) -> None:
        """Signal :meth:`stream` to exit after the current read timeout."""
        self._stop_event.set()
