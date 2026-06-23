"""Tests for features/time_series.py.

The critical correctness property tested here is **no future leakage**: a
rolling window at cycle *i* must only depend on cycles ≤ *i*.  A common
time-series bug is an off-by-one that allows a future observation to influence
a past feature, producing optimistic cross-validation scores that collapse at
deployment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riabms_host.features.time_series import cycle_to_cycle_delta, rolling_features


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_df(
    battery_id: str = "B1",
    n_cycles: int = 6,
    capacity_start: float = 2.0,
    capacity_step: float = -0.1,
    impedance_start: float = 0.10,
    impedance_step: float = 0.01,
) -> pd.DataFrame:
    n = n_cycles
    return pd.DataFrame(
        {
            "battery_id": battery_id,
            "cycle_index": list(range(n)),
            "capacity_ah": [capacity_start + i * capacity_step for i in range(n)],
            "total_impedance_ohm": [impedance_start + i * impedance_step for i in range(n)],
        }
    )


# ---------------------------------------------------------------------------
# rolling_features — no future leakage
# ---------------------------------------------------------------------------


class TestRollingFeatures:
    def test_future_spike_does_not_affect_past_rows(self) -> None:
        """A large anomaly in a future cycle must not change past rolling means.

        This is the canonical time-series leakage test: if the rolling window
        accidentally looks forward, the anomalous value at cycle 4 would raise
        the mean for cycles 0–3.
        """
        df = pd.DataFrame(
            {
                "battery_id": "B1",
                "cycle_index": [0, 1, 2, 3, 4],
                "capacity_ah": [1.0, 1.0, 1.0, 1.0, 999.0],
                "total_impedance_ohm": [0.1, 0.1, 0.1, 0.1, 0.1],
            }
        )
        result = rolling_features(df, window=3)

        # With window=3 and min_periods=3, cycles 0 and 1 are NaN (insufficient history).
        # Cycle 2 mean = mean([1.0, 1.0, 1.0]) = 1.0  (cycles 0,1,2)
        # Cycle 3 mean = mean([1.0, 1.0, 1.0]) = 1.0  (cycles 1,2,3)
        # The spike at cycle 4 must NOT influence cycles 0–3.
        row2 = result[result["cycle_index"] == 2].iloc[0]
        row3 = result[result["cycle_index"] == 3].iloc[0]
        assert row2["capacity_ah_rolling_mean"] == pytest.approx(1.0), (
            "cycle 2 rolling mean should be 1.0; future spike at cycle 4 must not leak backward"
        )
        assert row3["capacity_ah_rolling_mean"] == pytest.approx(1.0), (
            "cycle 3 rolling mean should be 1.0; future spike at cycle 4 must not leak backward"
        )

    def test_rolling_mean_uses_only_past_n_cycles(self) -> None:
        """Rolling mean at cycle i equals mean of cycles [i-window+1 .. i]."""
        # Capacity: [2.0, 1.9, 1.8, 1.7, 1.6, 1.5]
        df = _make_df(n_cycles=6, capacity_start=2.0, capacity_step=-0.1)
        result = rolling_features(df, window=3)

        # Cycle 2: mean([2.0, 1.9, 1.8]) = 1.9
        row2 = result[result["cycle_index"] == 2].iloc[0]
        assert row2["capacity_ah_rolling_mean"] == pytest.approx(1.9)

        # Cycle 5: mean([1.7, 1.6, 1.5]) = 1.6
        row5 = result[result["cycle_index"] == 5].iloc[0]
        assert row5["capacity_ah_rolling_mean"] == pytest.approx(1.6)

    def test_insufficient_history_rows_are_nan(self) -> None:
        """Rows with fewer than window prior cycles must have NaN rolling features."""
        df = _make_df(n_cycles=5)
        result = rolling_features(df, window=4)
        # Cycles 0,1,2 have < 4 cycles of history → NaN
        for cycle_idx in [0, 1, 2]:
            row = result[result["cycle_index"] == cycle_idx].iloc[0]
            assert pd.isna(row["capacity_ah_rolling_mean"]), (
                f"cycle {cycle_idx} has insufficient history; rolling mean must be NaN"
            )

    def test_rolling_slope_negative_for_declining_capacity(self) -> None:
        """Slope must be negative when capacity is strictly decreasing."""
        df = _make_df(n_cycles=6, capacity_start=2.0, capacity_step=-0.1)
        result = rolling_features(df, window=3)
        valid = result.dropna(subset=["capacity_ah_rolling_slope"])
        assert (valid["capacity_ah_rolling_slope"] < 0).all()

    def test_window_1_raises(self) -> None:
        df = _make_df()
        with pytest.raises(ValueError):
            rolling_features(df, window=1)

    def test_multiple_batteries_do_not_cross_contaminate(self) -> None:
        """Rolling window must be confined within a single battery."""
        # B1 has declining capacity; B2 has constant high capacity.
        b1 = _make_df("B1", n_cycles=4, capacity_start=1.0, capacity_step=-0.1)
        b2 = _make_df("B2", n_cycles=4, capacity_start=9.9, capacity_step=0.0)
        df = pd.concat([b1, b2], ignore_index=True)
        result = rolling_features(df, window=3)

        b2_rows = result[result["battery_id"] == "B2"].dropna(subset=["capacity_ah_rolling_mean"])
        assert (b2_rows["capacity_ah_rolling_mean"] > 9.0).all(), (
            "B2 rolling mean contaminated by B1 values (batteries must be independent)"
        )

    def test_unsorted_input_gives_same_result_as_sorted(self) -> None:
        """Row order in the input must not affect the result (sorted internally)."""
        df = _make_df(n_cycles=5)
        df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
        result_orig = rolling_features(df, window=3).sort_values(["battery_id", "cycle_index"])
        result_shuf = rolling_features(df_shuffled, window=3).sort_values(["battery_id", "cycle_index"])
        pd.testing.assert_series_equal(
            result_orig["capacity_ah_rolling_mean"].reset_index(drop=True),
            result_shuf["capacity_ah_rolling_mean"].reset_index(drop=True),
        )


# ---------------------------------------------------------------------------
# cycle_to_cycle_delta
# ---------------------------------------------------------------------------


class TestCycleToCycleDelta:
    def test_capacity_fade_rate_is_first_difference(self) -> None:
        df = pd.DataFrame(
            {
                "battery_id": "B1",
                "cycle_index": [0, 1, 2],
                "capacity_ah": [2.0, 1.8, 1.5],
                "total_impedance_ohm": [0.1, 0.12, 0.14],
            }
        )
        result = cycle_to_cycle_delta(df).sort_values("cycle_index")
        assert pd.isna(result["capacity_fade_rate"].iloc[0])
        assert result["capacity_fade_rate"].iloc[1] == pytest.approx(-0.2)
        assert result["capacity_fade_rate"].iloc[2] == pytest.approx(-0.3)

    def test_impedance_growth_rate_is_first_difference(self) -> None:
        df = pd.DataFrame(
            {
                "battery_id": "B1",
                "cycle_index": [0, 1, 2],
                "capacity_ah": [2.0, 1.8, 1.5],
                "total_impedance_ohm": [0.10, 0.12, 0.15],
            }
        )
        result = cycle_to_cycle_delta(df).sort_values("cycle_index")
        assert pd.isna(result["impedance_growth_rate"].iloc[0])
        assert result["impedance_growth_rate"].iloc[1] == pytest.approx(0.02)
        assert result["impedance_growth_rate"].iloc[2] == pytest.approx(0.03)

    def test_first_row_per_battery_is_nan(self) -> None:
        """First cycle per battery has no prior cycle to diff against."""
        b1 = _make_df("B1", n_cycles=3)
        b2 = _make_df("B2", n_cycles=3)
        df = pd.concat([b1, b2], ignore_index=True)
        result = cycle_to_cycle_delta(df)
        for bid in ["B1", "B2"]:
            first_row = result[result["battery_id"] == bid].sort_values("cycle_index").iloc[0]
            assert pd.isna(first_row["capacity_fade_rate"])

    def test_delta_confined_within_battery(self) -> None:
        """The diff between the last cycle of B1 and the first of B2 must not appear."""
        b1 = _make_df("B1", n_cycles=3, capacity_start=2.0, capacity_step=-0.1)
        b2 = _make_df("B2", n_cycles=3, capacity_start=5.0, capacity_step=0.0)
        df = pd.concat([b1, b2], ignore_index=True)
        result = cycle_to_cycle_delta(df)
        b2_first = result[result["battery_id"] == "B2"].sort_values("cycle_index").iloc[0]
        assert pd.isna(b2_first["capacity_fade_rate"]), (
            "B2's first delta should be NaN, not the diff across battery boundary"
        )
