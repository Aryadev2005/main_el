"""Parquet-backed telemetry logger for live ingestion sessions.

Each :meth:`TelemetryLogger.append` call buffers one packet in memory.
Every *flush_every* packets (and on :meth:`close`), a new row group is
appended to the Parquet file via a persistent ``pyarrow.parquet.ParquetWriter``.
The file is valid, readable Parquet after every flush.

Parquet is preferred over CSV because:
- Native dtype encoding (uint8/float32/…) eliminates silent precision loss.
- Row-group appends are atomic — a crash between flushes loses at most
  *flush_every* packets, never corrupts the already-written data.
- Downstream feature engineering reads directly from Parquet without parsing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from riabms_host.ingestion.packet_schema import TelemetryPacket
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_PATH = Path("data/processed/telemetry_log.parquet")
_DEFAULT_FLUSH_EVERY = 50

# PyArrow schema mirrors the TelemetryPacket field types from packet_spec.yaml.
_PACKET_SCHEMA = pa.schema(
    [
        ("timestamp", pa.uint32()),
        ("cell_id", pa.uint8()),
        ("impedance_magnitude_ohm", pa.float32()),
        ("impedance_phase_deg", pa.float32()),
        ("voltage_v", pa.float32()),
        ("current_a", pa.float32()),
        ("temperature_c", pa.float32()),
        ("soc_percent", pa.float32()),
        ("cycle_count", pa.uint16()),
        ("checksum", pa.uint8()),
    ]
)


class TelemetryLogger:
    """Buffers validated TelemetryPackets and flushes them to a Parquet file.

    Context-manager usage (recommended)::

        with TelemetryLogger(path=Path("data/processed/tele.parquet")) as log:
            for packet in reader.stream(...):
                log.append(packet)

    Manual usage::

        log = TelemetryLogger()
        log.append(packet)
        ...
        log.close()   # flushes remainder and closes writer

    Args:
        path: Destination Parquet file.  Parent directory is created if absent.
            Defaults to ``data/processed/telemetry_log.parquet`` relative to
            the working directory.
        flush_every: Number of packets to accumulate before writing a row
            group to disk.  Lower values reduce data loss on a crash;
            higher values reduce I/O overhead.
    """

    def __init__(
        self,
        path: Path = _DEFAULT_PATH,
        flush_every: int = _DEFAULT_FLUSH_EVERY,
    ) -> None:
        self._path = Path(path)
        self._flush_every = flush_every
        self._buffer: list[dict] = []
        self._writer: pq.ParquetWriter | None = None
        self._total_written: int = 0

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> TelemetryLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def append(self, packet: TelemetryPacket) -> None:
        """Buffer *packet*; flush to disk when buffer reaches *flush_every*."""
        self._buffer.append(packet.model_dump())
        if len(self._buffer) >= self._flush_every:
            self.flush()

    def flush(self) -> None:
        """Write the current buffer to the Parquet file as one row group.

        A no-op if the buffer is empty.
        """
        if not self._buffer:
            return

        df = pd.DataFrame(self._buffer)
        table = pa.Table.from_pandas(df, schema=_PACKET_SCHEMA, preserve_index=False)

        writer = self._get_writer()
        writer.write_table(table)

        self._total_written += len(self._buffer)
        logger.info(
            "Flushed %d packets to %s (session total: %d)",
            len(self._buffer),
            self._path,
            self._total_written,
        )
        self._buffer.clear()

    def close(self) -> None:
        """Flush remaining buffered packets and close the Parquet writer."""
        self.flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_writer(self) -> pq.ParquetWriter:
        """Lazily open the ParquetWriter on the first flush."""
        if self._writer is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(str(self._path), _PACKET_SCHEMA)
        return self._writer
