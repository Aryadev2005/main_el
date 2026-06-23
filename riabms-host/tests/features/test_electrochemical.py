"""Tests for features/electrochemical.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riabms_host.features.electrochemical import (
    compute_impedance_features,
    compute_rul_labels,
    compute_soh,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _soh_df(
    battery_id: str,
    cycle_indices: list[int],
    soh_values: list[float],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "battery_id": battery_id,
            "cycle_index": cycle_indices,
            "soh": soh_values,
        }
    )


# ---------------------------------------------------------------------------
# compute_soh
# ---------------------------------------------------------------------------


class TestComputeSoh:
    def test_basic_ratio(self) -> None:
        caps = pd.Series([2.0, 1.8, 1.6])
        soh = compute_soh(caps, rated_capacity_ah=2.0)
        np.testing.assert_allclose(soh.values, [100.0, 90.0, 80.0])

    def test_nan_propagated(self) -> None:
        caps = pd.Series([2.0, np.nan, 1.6])
        soh = compute_soh(caps, rated_capacity_ah=2.0)
        assert pd.isna(soh.iloc[1])
        assert soh.iloc[0] == pytest.approx(100.0)

    def test_zero_rated_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_soh(pd.Series([1.0]), rated_capacity_ah=0.0)

    def test_negative_rated_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_soh(pd.Series([1.0]), rated_capacity_ah=-1.0)


# ---------------------------------------------------------------------------
# compute_impedance_features
# ---------------------------------------------------------------------------


class TestComputeImpedanceFeatures:
    def test_total_impedance_is_sum(self) -> None:
        re = pd.Series([0.10, 0.12, 0.14])
        rct = pd.Series([0.05, 0.06, 0.07])
        feats = compute_impedance_features(re, rct)
        np.testing.assert_allclose(feats["total_impedance_ohm"].values, [0.15, 0.18, 0.21])

    def test_growth_rate_zero_at_first_cycle(self) -> None:
        re = pd.Series([0.10, 0.12])
        rct = pd.Series([0.05, 0.06])
        feats = compute_impedance_features(re, rct)
        assert feats["impedance_growth_rate"].iloc[0] == pytest.approx(0.0)

    def test_growth_rate_delta_vs_first(self) -> None:
        re = pd.Series([0.10, 0.15, 0.20])
        rct = pd.Series([0.05, 0.05, 0.05])
        feats = compute_impedance_features(re, rct)
        # total: [0.15, 0.20, 0.25]; first=0.15 → growth=[0.0, 0.05, 0.10]
        np.testing.assert_allclose(feats["impedance_growth_rate"].values, [0.0, 0.05, 0.10])

    def test_nan_first_cycle_uses_next_valid(self) -> None:
        re = pd.Series([np.nan, 0.12, 0.14])
        rct = pd.Series([np.nan, 0.06, 0.07])
        feats = compute_impedance_features(re, rct)
        # total: [NaN, 0.18, 0.21]; first valid = 0.18
        assert pd.isna(feats["total_impedance_ohm"].iloc[0])
        assert feats["impedance_growth_rate"].iloc[1] == pytest.approx(0.0)
        assert feats["impedance_growth_rate"].iloc[2] == pytest.approx(0.03)

    def test_all_nan_returns_nan_growth(self) -> None:
        re = pd.Series([np.nan, np.nan])
        rct = pd.Series([np.nan, np.nan])
        feats = compute_impedance_features(re, rct)
        assert feats["impedance_growth_rate"].isna().all()


# ---------------------------------------------------------------------------
# compute_rul_labels — censoring is the critical correctness requirement
# ---------------------------------------------------------------------------


class TestComputeRulLabels:
    def test_censored_when_soh_never_crosses_threshold(self) -> None:
        """Batteries that stay above EOL must be marked censored with NaN RUL."""
        df = _soh_df("B1", [0, 1, 2], [100.0, 95.0, 85.0])
        result = compute_rul_labels(df, eol_soh_threshold=80.0)
        assert result["censored"].all(), "all rows should be censored"
        assert result["rul"].isna().all(), "censored rows must have NaN RUL, not a guessed value"

    def test_not_censored_when_soh_crosses_threshold(self) -> None:
        df = _soh_df("B1", [0, 1, 2, 3], [100.0, 90.0, 85.0, 79.0])
        result = compute_rul_labels(df, eol_soh_threshold=80.0)
        assert not result["censored"].any()

    def test_rul_values_correct(self) -> None:
        """RUL = EOL_cycle - current_cycle for all cycles up to EOL."""
        # SoH crosses 80% at cycle 4 (first below threshold)
        df = _soh_df("B1", [0, 1, 2, 3, 4], [100.0, 95.0, 90.0, 85.0, 79.0])
        result = compute_rul_labels(df, eol_soh_threshold=80.0)
        expected = [4, 3, 2, 1, 0]
        actual = result.sort_values("cycle_index")["rul"].tolist()
        assert actual == expected

    def test_rul_clamped_to_zero_after_eol(self) -> None:
        """Cycles after EOL should have RUL=0, not a negative value."""
        df = _soh_df("B1", [0, 1, 2, 3, 4], [100.0, 90.0, 79.0, 70.0, 60.0])
        # EOL at cycle 2 (first < 80%)
        result = compute_rul_labels(df, eol_soh_threshold=80.0)
        post_eol = result[result["cycle_index"] > 2]
        assert (post_eol["rul"] == 0).all()

    def test_mixed_batteries_censored_and_not(self) -> None:
        """Censoring is per-battery; one battery can be censored while another is not."""
        b1 = _soh_df("B1", [0, 1, 2], [100.0, 90.0, 79.0])   # crosses 80%
        b2 = _soh_df("B2", [0, 1, 2], [100.0, 95.0, 90.0])   # never crosses
        df = pd.concat([b1, b2], ignore_index=True)
        result = compute_rul_labels(df, eol_soh_threshold=80.0)

        b1_rows = result[result["battery_id"] == "B1"]
        b2_rows = result[result["battery_id"] == "B2"]

        assert not b1_rows["censored"].any(), "B1 reached EOL — should not be censored"
        assert b2_rows["censored"].all(), "B2 never reached EOL — must be censored"
        assert b2_rows["rul"].isna().all(), "censored battery must have NaN RUL"

    def test_custom_eol_threshold(self) -> None:
        # 89.0 is strictly below 90.0; the boundary value 90.0 is NOT below the threshold.
        df = _soh_df("B1", [0, 1, 2], [100.0, 89.0, 74.0])
        result_90 = compute_rul_labels(df, eol_soh_threshold=90.0)
        # EOL at cycle 1 (first cycle where SoH < 90%) → RUL = [1, 0, 0]
        result_90 = result_90.sort_values("cycle_index")
        assert result_90["rul"].tolist() == [1.0, 0.0, 0.0]

    def test_missing_required_column_raises(self) -> None:
        df = pd.DataFrame({"battery_id": ["B1"], "cycle_index": [0]})
        with pytest.raises(KeyError):
            compute_rul_labels(df)

    def test_unsorted_input_still_correct(self) -> None:
        """Input row order must not affect RUL assignment."""
        df = _soh_df("B1", [4, 2, 0, 1, 3], [79.0, 90.0, 100.0, 95.0, 85.0])
        result = compute_rul_labels(df, eol_soh_threshold=80.0)
        result = result.sort_values("cycle_index")
        assert result["rul"].tolist() == [4.0, 3.0, 2.0, 1.0, 0.0]
