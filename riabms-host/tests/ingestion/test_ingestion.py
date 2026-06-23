"""Tests for the ingestion sub-package.

Covers:
- TelemetryPacket field validators
- _parse_line: checksum mismatch → None + warning (not exception)
- _parse_line: malformed frames → None + warning
- MockTelemetryEmitter: every emitted packet passes TelemetryPacket validation
- MockTelemetryEmitter: round-trip checksum (emitter → _parse_line succeeds)
- TelemetryLogger: appends across multiple flush cycles without corruption
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq
import pytest

from riabms_host.ingestion.logger import TelemetryLogger
from riabms_host.ingestion.mock_emitter import MockTelemetryEmitter, _packet_to_line
from riabms_host.ingestion.packet_schema import TelemetryPacket
from riabms_host.ingestion.serial_reader import _parse_line, _xor_checksum


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_packet(**overrides) -> TelemetryPacket:
    """Build a minimal valid TelemetryPacket, applying any overrides."""
    defaults: dict = dict(
        timestamp=1000,
        cell_id=0,
        impedance_magnitude_ohm=0.120,
        impedance_phase_deg=-8.0,
        voltage_v=3.8,
        current_a=-1.0,
        temperature_c=25.0,
        soc_percent=80.0,
        cycle_count=5,
        checksum=0,
    )
    defaults.update(overrides)
    return TelemetryPacket(**defaults)


def _packet_to_valid_line(packet: TelemetryPacket) -> str:
    """Serialise *packet* to a correctly-checksummed ASCII CSV string."""
    return _packet_to_line(packet).decode("ascii").strip()


# ---------------------------------------------------------------------------
# TelemetryPacket — field validators
# ---------------------------------------------------------------------------


class TestTelemetryPacket:
    def test_valid_packet_constructs(self) -> None:
        p = _make_packet()
        assert p.voltage_v == pytest.approx(3.8)
        assert p.cell_id == 0

    def test_voltage_below_min_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(voltage_v=2.4)

    def test_voltage_above_max_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(voltage_v=4.3)

    def test_cell_id_out_of_pack_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(cell_id=3)

    def test_negative_cell_id_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(cell_id=-1)

    def test_soc_above_100_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(soc_percent=100.1)

    def test_soc_below_0_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(soc_percent=-0.1)

    def test_current_exceeds_max_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(current_a=5.1)

    def test_temperature_too_hot_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(temperature_c=80.1)

    def test_impedance_magnitude_negative_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(impedance_magnitude_ohm=-0.001)

    def test_cycle_count_overflow_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(cycle_count=65536)

    def test_checksum_overflow_raises(self) -> None:
        with pytest.raises(Exception):
            _make_packet(checksum=256)

    def test_boundary_voltage_min_valid(self) -> None:
        p = _make_packet(voltage_v=2.5)
        assert p.voltage_v == pytest.approx(2.5)

    def test_boundary_voltage_max_valid(self) -> None:
        p = _make_packet(voltage_v=4.2)
        assert p.voltage_v == pytest.approx(4.2)


# ---------------------------------------------------------------------------
# _parse_line — happy path
# ---------------------------------------------------------------------------


class TestParseLineHappyPath:
    def test_valid_line_returns_packet(self) -> None:
        packet = _make_packet()
        line = _packet_to_valid_line(packet)
        result = _parse_line(line)
        assert result is not None
        assert result.voltage_v == pytest.approx(3.8)
        assert result.cell_id == 0

    def test_parsed_checksum_stored_on_packet(self) -> None:
        packet = _make_packet()
        line = _packet_to_valid_line(packet)
        result = _parse_line(line)
        assert result is not None
        parts = line.split(",")
        assert result.checksum == int(parts[-1])


# ---------------------------------------------------------------------------
# _parse_line — checksum mismatch must return None and log a warning
# ---------------------------------------------------------------------------


class TestParseLineChecksumMismatch:
    def test_bad_checksum_returns_none(self) -> None:
        packet = _make_packet()
        parts = _packet_to_valid_line(packet).split(",")
        parts[-1] = str((int(parts[-1]) + 1) % 256)  # flip checksum

        with patch("riabms_host.ingestion.serial_reader.logger"):
            result = _parse_line(",".join(parts))

        assert result is None, "checksum mismatch must return None, never raise"

    def test_bad_checksum_logs_warning(self) -> None:
        packet = _make_packet()
        parts = _packet_to_valid_line(packet).split(",")
        parts[-1] = str((int(parts[-1]) + 1) % 256)

        with patch("riabms_host.ingestion.serial_reader.logger") as mock_log:
            _parse_line(",".join(parts))

        warning_msgs = [str(c) for c in mock_log.warning.call_args_list]
        assert any(
            "checksum" in m.lower() or "mismatch" in m.lower()
            for m in warning_msgs
        ), f"Expected a checksum warning; got: {warning_msgs}"

    def test_corrupted_data_field_triggers_mismatch(self) -> None:
        """Changing a data byte while keeping the checksum field intact must fail."""
        packet = _make_packet()
        parts = _packet_to_valid_line(packet).split(",")
        parts[4] = "3.9"  # voltage changed, checksum not updated

        with patch("riabms_host.ingestion.serial_reader.logger"):
            result = _parse_line(",".join(parts))

        assert result is None


# ---------------------------------------------------------------------------
# _parse_line — malformed frames
# ---------------------------------------------------------------------------


class TestParseLineMalformed:
    def test_too_few_fields_returns_none_with_warning(self) -> None:
        with patch("riabms_host.ingestion.serial_reader.logger") as mock_log:
            result = _parse_line("1000,0,0.12,-8.0,3.8")

        assert result is None
        warning_msgs = [str(c) for c in mock_log.warning.call_args_list]
        assert any("field" in m.lower() or "alformed" in m for m in warning_msgs)

    def test_non_numeric_timestamp_returns_none(self) -> None:
        line = "BOOT,0,0.12,-8.0,3.8,-1.0,25.0,80.0,5,99"
        with patch("riabms_host.ingestion.serial_reader.logger"):
            result = _parse_line(line)
        assert result is None

    def test_non_numeric_checksum_returns_none(self) -> None:
        packet = _make_packet()
        parts = _packet_to_valid_line(packet).split(",")
        parts[-1] = "XX"
        with patch("riabms_host.ingestion.serial_reader.logger"):
            result = _parse_line(",".join(parts))
        assert result is None

    def test_out_of_range_voltage_returns_none(self) -> None:
        """Frame with valid checksum but physically impossible voltage is rejected."""
        packet = _make_packet()
        parts = _packet_to_valid_line(packet).split(",")
        parts[4] = "5.0"  # voltage_v > 4.2 V
        parts[-1] = str(_xor_checksum(",".join(parts[:9])))  # recompute checksum

        with patch("riabms_host.ingestion.serial_reader.logger"):
            result = _parse_line(",".join(parts))

        assert result is None


# ---------------------------------------------------------------------------
# MockTelemetryEmitter — validity and checksum round-trip
# ---------------------------------------------------------------------------


class TestMockTelemetryEmitter:
    def test_emit_one_returns_valid_packet(self) -> None:
        emitter = MockTelemetryEmitter(seed=42)
        try:
            packet = emitter.emit_one()
        finally:
            emitter.stop()

        assert isinstance(packet, TelemetryPacket)
        assert 0 <= packet.cell_id <= 2
        assert 2.5 <= packet.voltage_v <= 4.2
        assert 0.0 <= packet.soc_percent <= 100.0
        assert 0.0 <= packet.impedance_magnitude_ohm <= 2.0

    def test_cell_id_cycles_0_1_2(self) -> None:
        emitter = MockTelemetryEmitter(seed=0)
        try:
            packets = [emitter.emit_one() for _ in range(6)]
        finally:
            emitter.stop()

        assert [p.cell_id for p in packets] == [0, 1, 2, 0, 1, 2]

    def test_30_packets_all_valid(self) -> None:
        emitter = MockTelemetryEmitter(seed=7)
        try:
            for _ in range(30):
                p = emitter.emit_one()
                assert 2.5 <= p.voltage_v <= 4.2
                assert -5.0 <= p.current_a <= 5.0
                assert -20.0 <= p.temperature_c <= 80.0
                assert 0.0 <= p.impedance_magnitude_ohm <= 2.0
        finally:
            emitter.stop()

    def test_checksum_round_trip_via_parse_line(self) -> None:
        """Lines written by the emitter must parse cleanly through _parse_line."""
        emitter = MockTelemetryEmitter(seed=99)
        try:
            for _ in range(10):
                packet = emitter.emit_one()
                line = _packet_to_valid_line(packet)
                result = _parse_line(line)
                assert result is not None, (
                    f"_parse_line rejected an emitted line: {line!r}"
                )
                assert result.voltage_v == pytest.approx(packet.voltage_v)
        finally:
            emitter.stop()

    def test_soc_drains_over_time(self) -> None:
        emitter = MockTelemetryEmitter(seed=1)
        try:
            first = emitter.emit_one()
            for _ in range(98):
                emitter.emit_one()
            last = emitter.emit_one()  # 33rd packet for cell 0
        finally:
            emitter.stop()

        # After 33 full rounds, SoC for cell 0 must have decreased from 100.
        assert last.soc_percent < first.soc_percent


# ---------------------------------------------------------------------------
# TelemetryLogger — Parquet append correctness
# ---------------------------------------------------------------------------


class TestTelemetryLogger:
    def test_single_flush_writes_rows(self, tmp_path: Path) -> None:
        p = tmp_path / "tele.parquet"
        with TelemetryLogger(path=p, flush_every=3) as log:
            for i in range(3):
                log.append(_make_packet(timestamp=i * 100))

        df = pd.read_parquet(p)
        assert len(df) == 3

    def test_partial_buffer_flushed_on_close(self, tmp_path: Path) -> None:
        p = tmp_path / "tele.parquet"
        log = TelemetryLogger(path=p, flush_every=10)
        log.append(_make_packet(timestamp=1))
        log.append(_make_packet(timestamp=2))
        log.close()

        df = pd.read_parquet(p)
        assert len(df) == 2

    def test_appends_across_multiple_flush_cycles(self, tmp_path: Path) -> None:
        p = tmp_path / "tele.parquet"
        n_packets = 13  # 2 full flushes of 5, remainder of 3 flushed on close
        with TelemetryLogger(path=p, flush_every=5) as log:
            for i in range(n_packets):
                log.append(_make_packet(timestamp=i * 100))

        df = pd.read_parquet(p)
        assert len(df) == n_packets

    def test_no_row_loss_across_flush_cycles(self, tmp_path: Path) -> None:
        """Every timestamp written must appear exactly once in the Parquet file."""
        p = tmp_path / "tele.parquet"
        timestamps = list(range(0, 2200, 100))  # 22 packets
        with TelemetryLogger(path=p, flush_every=5) as log:
            for ts in timestamps:
                log.append(_make_packet(timestamp=ts))

        df = pd.read_parquet(p)
        assert sorted(df["timestamp"].tolist()) == timestamps

    def test_column_dtypes_match_packet_spec(self, tmp_path: Path) -> None:
        p = tmp_path / "tele.parquet"
        with TelemetryLogger(path=p, flush_every=2) as log:
            log.append(_make_packet(cell_id=1, cycle_count=10))
            log.append(_make_packet(cell_id=2, cycle_count=11))

        schema = pq.read_schema(str(p))
        field_types = {f.name: str(f.type) for f in schema}

        assert field_types["timestamp"] == "uint32"
        assert field_types["cell_id"] == "uint8"
        assert field_types["voltage_v"] == "float"
        assert field_types["cycle_count"] == "uint16"

    def test_context_manager_flushes_on_exception(self, tmp_path: Path) -> None:
        """__exit__ must flush even when the body raises."""
        p = tmp_path / "tele.parquet"
        with pytest.raises(RuntimeError):
            with TelemetryLogger(path=p, flush_every=10) as log:
                log.append(_make_packet(timestamp=42))
                raise RuntimeError("simulated crash")

        df = pd.read_parquet(p)
        assert len(df) == 1
        assert int(df["timestamp"].iloc[0]) == 42
