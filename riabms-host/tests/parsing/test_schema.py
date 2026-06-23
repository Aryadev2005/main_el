"""Tests for parsing/schema.py — pandera validation, warn-not-crash contract."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from riabms_host.parsing.schema import (
    NASA_CYCLE_SCHEMA,
    OXFORD_SEGMENT_SCHEMA,
    validate_nasa_df,
    validate_oxford_df,
)


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _valid_nasa_df(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "battery_id": [f"B000{i}" for i in range(n)],
            "cycle_index": list(range(n)),
            "cycle_type": ["discharge", "charge", "impedance"][:n],
            "ambient_temperature_c": [24.0] * n,
            "capacity_ah": [1.5, np.nan, np.nan][:n],
            "re_ohm": [np.nan, np.nan, 0.14][:n],
            "rct_ohm": [np.nan, np.nan, 0.05][:n],
            "voltage_measured": [np.array([4.0, 3.9])] * n,  # object column
            "current_measured": [np.array([-0.5])] * n,
            "time": [np.array([0.0, 1.0])] * n,
        }
    )


def _valid_oxford_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell_id": ["Cell1", "Cell1"],
            "segment_index": [0, 1],
            "segment_type": ["charge", "discharge"],
            "capacity_ah": [0.74, 0.68],
            "voltage_v": [np.array([4.0, 4.1]), np.array([3.9, 3.5])],
            "current_a": [np.array([0.74, 0.74]), np.array([-0.74, -0.74])],
            "temperature_c": [np.array([40.0]), np.array([40.0])],
            "time_s": [np.array([0.0, 1.0]), np.array([0.0, 1.0])],
        }
    )


# ---------------------------------------------------------------------------
# NASA schema — happy path
# ---------------------------------------------------------------------------


class TestNasaCycleSchema:
    def test_valid_df_passes(self) -> None:
        df = _valid_nasa_df()
        result = validate_nasa_df(df, battery_id="B0005")
        assert len(result) == len(df)

    def test_battery_id_coerced_to_str(self) -> None:
        df = _valid_nasa_df(1)
        df["battery_id"] = 5  # integer, should be coerced
        result = validate_nasa_df(df)
        assert result["battery_id"].dtype == object  # str

    def test_empty_df_passes_without_error(self) -> None:
        result = validate_nasa_df(pd.DataFrame())
        assert result.empty


# ---------------------------------------------------------------------------
# NASA schema — out-of-range values: warn but don't crash
# ---------------------------------------------------------------------------


class TestNasaSchemaOutOfRange:
    def test_temperature_above_60_logs_warning_not_exception(self) -> None:
        df = _valid_nasa_df(1)
        df["ambient_temperature_c"] = 99.0  # above 60°C limit

        with patch("riabms_host.parsing.schema.logger") as mock_logger:
            result = validate_nasa_df(df, battery_id="B0005")

        # MUST return data — never crash
        assert len(result) == 1
        warning_msgs = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("Data-quality" in m for m in warning_msgs)

    def test_negative_capacity_logs_warning(self) -> None:
        df = _valid_nasa_df(1)
        df["capacity_ah"] = -0.5  # negative capacity

        with patch("riabms_host.parsing.schema.logger") as mock_logger:
            result = validate_nasa_df(df, battery_id="B0005")

        assert len(result) == 1
        warning_msgs = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("Data-quality" in m for m in warning_msgs)

    def test_invalid_cycle_type_logs_warning(self) -> None:
        df = _valid_nasa_df(1)
        df["cycle_type"] = "unknown_type"

        with patch("riabms_host.parsing.schema.logger") as mock_logger:
            result = validate_nasa_df(df, battery_id="B0005")

        assert len(result) == 1
        warning_msgs = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("Data-quality" in m for m in warning_msgs)

    def test_negative_re_ohm_logs_warning(self) -> None:
        df = _valid_nasa_df(1)
        df["re_ohm"] = -0.01

        with patch("riabms_host.parsing.schema.logger") as mock_logger:
            result = validate_nasa_df(df)

        assert len(result) == 1
        warning_msgs = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("Data-quality" in m for m in warning_msgs)

    def test_raise_on_error_true_raises(self) -> None:
        df = _valid_nasa_df(1)
        df["ambient_temperature_c"] = 999.0
        with pytest.raises(Exception):
            validate_nasa_df(df, raise_on_error=True)


# ---------------------------------------------------------------------------
# Oxford schema
# ---------------------------------------------------------------------------


class TestOxfordSegmentSchema:
    def test_valid_oxford_df_passes(self) -> None:
        df = _valid_oxford_df()
        result = validate_oxford_df(df)
        assert len(result) == len(df)

    def test_invalid_segment_type_logs_warning(self) -> None:
        df = _valid_oxford_df()
        df["segment_type"] = "rest"  # not in allowed values

        with patch("riabms_host.parsing.schema.logger") as mock_logger:
            result = validate_oxford_df(df)

        assert len(result) == len(df)
        warning_msgs = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("Data-quality" in m for m in warning_msgs)

    def test_nullable_capacity_passes_nan(self) -> None:
        df = _valid_oxford_df()
        df["capacity_ah"] = np.nan
        result = validate_oxford_df(df)
        assert len(result) == len(df)
