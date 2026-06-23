"""Tests for parsing/nasa_pcoe_parser.py.

All tests mock ``load_mat_struct`` so no real .mat file is needed.
The fixture ``_battery_dict`` returns a realistic two-cycle parsed dict
(one discharge, one impedance) that mimics what ``_mat_struct_to_dict``
produces on a real NASA PCoE file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from riabms_host.parsing.nasa_pcoe_parser import (
    NASAPCoEParser,
    _parse_datetime,
    _safe_array,
    _to_float,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_battery_dict(
    battery_id: str = "B0005",
    n_discharge: int = 1,
    n_impedance: int = 1,
) -> dict:
    """Return a dict in the shape produced by load_mat_struct for a NASA file."""
    cycles: list[dict] = []
    for i in range(n_discharge):
        cycles.append({
            "type": "discharge",
            "ambient_temperature": 24.0 + i * 0.1,
            "time": np.array([2007., 5., 29., 18., 35., 14.]),
            "data": {
                "Voltage_measured": np.array([4.0, 3.9, 3.8, 3.5]),
                "Current_measured": np.array([-0.5, -0.5, -0.5, -0.5]),
                "Time": np.array([0., 1., 2., 3.]),
                "Capacity": np.array([0.4, 0.8, 1.2, 1.5]),
            },
        })
    for i in range(n_impedance):
        cycles.append({
            "type": "impedance",
            "ambient_temperature": 24.0,
            "time": np.array([2007., 5., 30., 10., 0., 0.]),
            "data": {"Re": np.float64(0.14), "Rct": np.float64(0.05)},
        })
    return {battery_id: {"cycle": cycles}}


# ---------------------------------------------------------------------------
# _to_float
# ---------------------------------------------------------------------------


class TestToFloat:
    def test_converts_numpy_scalar(self) -> None:
        assert _to_float(np.float64(3.14)) == pytest.approx(3.14)

    def test_converts_numpy_array_single(self) -> None:
        assert _to_float(np.array([2.5])) == pytest.approx(2.5)

    def test_returns_fallback_for_none(self) -> None:
        assert np.isnan(_to_float(None))

    def test_returns_fallback_for_empty_array(self) -> None:
        assert np.isnan(_to_float(np.array([])))

    def test_returns_fallback_for_non_numeric(self) -> None:
        assert np.isnan(_to_float("not a number"))


# ---------------------------------------------------------------------------
# _safe_array
# ---------------------------------------------------------------------------


class TestSafeArray:
    def test_returns_numpy_array(self) -> None:
        d = {"V": np.array([1.0, 2.0, 3.0])}
        arr = _safe_array(d, "V")
        np.testing.assert_array_equal(arr, [1.0, 2.0, 3.0])

    def test_returns_none_for_missing_key(self) -> None:
        assert _safe_array({}, "missing") is None

    def test_returns_none_for_empty_array(self) -> None:
        assert _safe_array({"V": np.array([])}, "V") is None

    def test_converts_list_to_array(self) -> None:
        arr = _safe_array({"V": [1, 2, 3]}, "V")
        assert arr is not None
        np.testing.assert_array_equal(arr, [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# _parse_datetime
# ---------------------------------------------------------------------------


class TestParseDatetime:
    def test_valid_date_vector(self) -> None:
        ts = _parse_datetime(np.array([2007., 5., 29., 18., 35., 14.]))
        assert ts == pd.Timestamp("2007-05-29 18:35:14")

    def test_returns_nat_for_none(self) -> None:
        assert pd.isna(_parse_datetime(None))

    def test_returns_nat_for_too_short_vector(self) -> None:
        assert pd.isna(_parse_datetime(np.array([2007., 5.])))

    def test_returns_nat_for_invalid_date(self) -> None:
        assert pd.isna(_parse_datetime(np.array([2007., 13., 1., 0., 0., 0.])))


# ---------------------------------------------------------------------------
# NASAPCoEParser.parse_battery_file
# ---------------------------------------------------------------------------


class TestParseBatteryFile:
    def _run(self, data: dict, mat_name: str = "B0005.mat") -> pd.DataFrame:
        with patch(
            "riabms_host.parsing.nasa_pcoe_parser.load_mat_struct",
            return_value=data,
        ):
            return NASAPCoEParser().parse_battery_file(Path(mat_name))

    def test_returns_one_row_per_cycle(self) -> None:
        data = _make_battery_dict(n_discharge=2, n_impedance=1)
        df = self._run(data)
        assert len(df) == 3

    def test_battery_id_column_correct(self) -> None:
        df = self._run(_make_battery_dict("B0006"))
        assert (df["battery_id"] == "B0006").all()

    def test_cycle_index_is_zero_based_sequential(self) -> None:
        df = self._run(_make_battery_dict(n_discharge=3))
        assert list(df["cycle_index"]) == [0, 1, 2, 3]  # 3 discharge + 1 impedance

    def test_discharge_capacity_is_last_capacity_value(self) -> None:
        df = self._run(_make_battery_dict(n_discharge=1, n_impedance=0))
        discharge_row = df[df["cycle_type"] == "discharge"].iloc[0]
        assert discharge_row["capacity_ah"] == pytest.approx(1.5)

    def test_discharge_capacity_nan_for_impedance(self) -> None:
        df = self._run(_make_battery_dict(n_discharge=0, n_impedance=1))
        assert pd.isna(df["capacity_ah"].iloc[0])

    def test_impedance_re_and_rct_extracted(self) -> None:
        df = self._run(_make_battery_dict(n_discharge=0, n_impedance=1))
        row = df[df["cycle_type"] == "impedance"].iloc[0]
        assert row["re_ohm"] == pytest.approx(0.14)
        assert row["rct_ohm"] == pytest.approx(0.05)

    def test_impedance_re_rct_nan_for_discharge(self) -> None:
        df = self._run(_make_battery_dict(n_discharge=1, n_impedance=0))
        row = df[df["cycle_type"] == "discharge"].iloc[0]
        assert pd.isna(row["re_ohm"])
        assert pd.isna(row["rct_ohm"])

    def test_datetime_parsed_correctly(self) -> None:
        df = self._run(_make_battery_dict())
        assert df["datetime"].iloc[0] == pd.Timestamp("2007-05-29 18:35:14")

    def test_voltage_measured_is_array(self) -> None:
        df = self._run(_make_battery_dict(n_discharge=1, n_impedance=0))
        arr = df["voltage_measured"].iloc[0]
        np.testing.assert_array_almost_equal(arr, [4.0, 3.9, 3.8, 3.5])

    def test_raises_on_empty_mat_data(self) -> None:
        with pytest.raises(ValueError, match="No battery variable"):
            self._run({})

    def test_returns_empty_df_when_cycle_field_missing(self) -> None:
        data = {"B0005": {"no_cycle_here": 42}}
        df = self._run(data)
        assert df.empty

    # ── Defensive / missing-field tests ──────────────────────────────

    def test_missing_capacity_field_gives_nan_not_crash(self) -> None:
        data = {
            "B0005": {
                "cycle": [
                    {
                        "type": "discharge",
                        "ambient_temperature": 24.0,
                        "time": np.array([2007., 5., 29., 18., 0., 0.]),
                        "data": {
                            "Voltage_measured": np.array([4.0, 3.5]),
                            # 'Capacity' intentionally absent
                        },
                    }
                ]
            }
        }
        with patch("riabms_host.parsing.nasa_pcoe_parser.load_mat_struct", return_value=data):
            with patch("riabms_host.parsing.nasa_pcoe_parser.logger") as mock_logger:
                df = NASAPCoEParser().parse_battery_file(Path("B0005.mat"))

        assert len(df) == 1
        assert pd.isna(df["capacity_ah"].iloc[0])
        warning_msgs = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("Capacity" in m for m in warning_msgs)

    def test_missing_re_field_gives_nan_not_crash(self) -> None:
        data = {
            "B0005": {
                "cycle": [
                    {
                        "type": "impedance",
                        "ambient_temperature": 24.0,
                        "time": np.array([2007., 5., 29., 18., 0., 0.]),
                        "data": {},  # Re and Rct deliberately absent
                    }
                ]
            }
        }
        with patch("riabms_host.parsing.nasa_pcoe_parser.load_mat_struct", return_value=data):
            with patch("riabms_host.parsing.nasa_pcoe_parser.logger") as mock_logger:
                df = NASAPCoEParser().parse_battery_file(Path("B0005.mat"))

        assert len(df) == 1
        assert pd.isna(df["re_ohm"].iloc[0])
        assert pd.isna(df["rct_ohm"].iloc[0])
        warning_msgs = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("'Re' missing" in m for m in warning_msgs)

    def test_malformed_cycle_element_gives_nan_row_with_warning(self) -> None:
        data = {
            "B0005": {
                "cycle": [
                    "this is not a dict at all",  # deliberately malformed
                ]
            }
        }
        with patch("riabms_host.parsing.nasa_pcoe_parser.load_mat_struct", return_value=data):
            with patch("riabms_host.parsing.nasa_pcoe_parser.logger") as mock_logger:
                df = NASAPCoEParser().parse_battery_file(Path("B0005.mat"))

        assert len(df) == 1  # row is present, not dropped
        assert pd.isna(df["capacity_ah"].iloc[0])
        warning_msgs = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("expected dict" in m for m in warning_msgs)

    def test_single_cycle_battery_handled(self) -> None:
        """squeeze_me turns a 1-element cycle array into a bare dict."""
        # Simulate the case where _mat_struct_to_dict produced a bare dict
        # (not a list) for the cycle field.
        data = {
            "B0005": {
                "cycle": {   # <── bare dict, not a list
                    "type": "charge",
                    "ambient_temperature": 24.0,
                    "time": np.array([2007., 5., 29., 18., 0., 0.]),
                    "data": {"Voltage_measured": np.array([3.9, 4.1])},
                }
            }
        }
        with patch("riabms_host.parsing.nasa_pcoe_parser.load_mat_struct", return_value=data):
            df = NASAPCoEParser().parse_battery_file(Path("B0005.mat"))

        assert len(df) == 1
        assert df["cycle_type"].iloc[0] == "charge"


# ---------------------------------------------------------------------------
# NASAPCoEParser.parse_all
# ---------------------------------------------------------------------------


class TestParseAll:
    def test_parse_all_concatenates_multiple_files(self, tmp_path: Path) -> None:
        (tmp_path / "B0005.mat").write_bytes(b"placeholder")
        (tmp_path / "B0006.mat").write_bytes(b"placeholder")

        def _fake_load(path: Path) -> dict:
            battery_id = path.stem
            return _make_battery_dict(battery_id)

        with patch(
            "riabms_host.parsing.nasa_pcoe_parser.load_mat_struct",
            side_effect=_fake_load,
        ):
            df = NASAPCoEParser().parse_all(tmp_path)

        assert set(df["battery_id"].unique()) == {"B0005", "B0006"}

    def test_parse_all_empty_dir_returns_empty_df(self, tmp_path: Path) -> None:
        df = NASAPCoEParser().parse_all(tmp_path)
        assert df.empty

    def test_parse_all_skips_bad_file_and_continues(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "B0005.mat").write_bytes(b"placeholder")
        (tmp_path / "B0006.mat").write_bytes(b"placeholder")

        call_count = 0

        def _fake_load(path: Path) -> dict:
            nonlocal call_count
            call_count += 1
            if "B0005" in path.name:
                raise ValueError("simulated parse failure")
            return _make_battery_dict("B0006")

        with patch(
            "riabms_host.parsing.nasa_pcoe_parser.load_mat_struct",
            side_effect=_fake_load,
        ):
            df = NASAPCoEParser().parse_all(tmp_path)

        assert call_count == 2
        assert "B0006" in df["battery_id"].values
        assert "B0005" not in df["battery_id"].values
