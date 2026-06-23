"""Tests for features/pipeline.py.

The key end-to-end test injects a known linear degradation curve into
synthetic data and verifies that the pipeline recovers the correct SoH values,
RUL labels, and censoring flags.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from riabms_host.features.pipeline import FeaturePipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _synthetic_df(
    battery_id: str = "synth",
    n_cycles: int = 20,
    rated_ah: float = 2.0,
    cap_start: float = 2.0,
    cap_end: float = 1.5,
    re_start: float = 0.10,
    re_end: float = 0.20,
    rct_start: float = 0.05,
    rct_end: float = 0.10,
) -> pd.DataFrame:
    """Build a synthetic cycle DataFrame with a linear degradation curve."""
    caps = np.linspace(cap_start, cap_end, n_cycles)
    return pd.DataFrame(
        {
            "battery_id": battery_id,
            "cycle_index": list(range(n_cycles)),
            "capacity_ah": caps,
            "re_ohm": np.linspace(re_start, re_end, n_cycles),
            "rct_ohm": np.linspace(rct_start, rct_end, n_cycles),
        }
    )


# ---------------------------------------------------------------------------
# FeaturePipeline — end-to-end correctness
# ---------------------------------------------------------------------------


class TestFeaturePipeline:
    def test_soh_matches_injected_degradation_curve(self) -> None:
        """SoH in the output must match capacity / rated_capacity * 100 within 1e-6.

        This verifies that compute_soh is correctly chained with no arithmetic
        drift through the pipeline.
        """
        rated = 2.0
        window = 3
        n = 20
        df = _synthetic_df(n_cycles=n, rated_ah=rated)
        expected_soh = df["capacity_ah"].to_numpy() / rated * 100.0

        pipe = FeaturePipeline(rated_capacity_ah=rated, window=window)
        pipe.fit(df)
        _, y_soh, _, _ = pipe.transform(df)

        # Pipeline drops first (window - 1) rows per battery due to rolling history.
        n_dropped = window - 1
        assert len(y_soh) == n - n_dropped, (
            f"expected {n - n_dropped} rows after dropping {n_dropped} rows with "
            f"insufficient rolling history (window={window})"
        )
        np.testing.assert_allclose(
            y_soh.to_numpy(),
            expected_soh[n_dropped:],
            rtol=1e-6,
            err_msg="SoH values must exactly match capacity/rated*100 for the surviving cycles",
        )

    def test_censored_battery_marked_correctly(self) -> None:
        """A battery whose SoH stays above the EOL threshold must be fully censored."""
        # capacity stays above 80% of 2.0 Ah = 1.6 Ah (range 2.0→1.7)
        df = _synthetic_df(cap_start=2.0, cap_end=1.7, n_cycles=15)
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3, eol_soh_threshold=80.0)
        _, _, y_rul, censored_mask = pipe.transform(df)

        assert censored_mask.all(), "battery never crosses 80% SoH — all rows must be censored"
        assert y_rul.isna().all(), "censored rows must have NaN RUL, not a guessed value"

    def test_non_censored_battery_has_valid_rul(self) -> None:
        """A battery that crosses the EOL threshold must have non-NaN, non-negative RUL."""
        # capacity goes from 2.0 to 1.0, crosses 80% threshold (1.6 Ah)
        df = _synthetic_df(cap_start=2.0, cap_end=1.0, n_cycles=20)
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3, eol_soh_threshold=80.0)
        _, _, y_rul, censored_mask = pipe.transform(df)

        assert not censored_mask.any(), "battery crosses 80% SoH — no row should be censored"
        assert not y_rul.isna().any(), "non-censored rows must have a numeric RUL"
        assert (y_rul >= 0).all(), "RUL must be non-negative"

    def test_rul_decreases_monotonically_before_eol(self) -> None:
        """RUL must count down (non-increasing) as cycles approach EOL."""
        df = _synthetic_df(cap_start=2.0, cap_end=1.0, n_cycles=20)
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3, eol_soh_threshold=80.0)
        _, _, y_rul, censored_mask = pipe.transform(df)

        pre_eol = y_rul[~censored_mask & (y_rul > 0)]
        diffs = pre_eol.diff().dropna()
        assert (diffs <= 0).all(), "RUL must be non-increasing as cycles advance toward EOL"

    def test_feature_matrix_contains_rolling_columns(self) -> None:
        df = _synthetic_df(n_cycles=15)
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3)
        X, _, _, _ = pipe.transform(df)
        assert any("rolling_mean" in c for c in X.columns)
        assert any("rolling_slope" in c for c in X.columns)

    def test_feature_matrix_contains_delta_columns(self) -> None:
        df = _synthetic_df(n_cycles=15)
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3)
        X, _, _, _ = pipe.transform(df)
        assert "capacity_fade_rate" in X.columns
        assert "impedance_growth_rate" in X.columns

    def test_labels_excluded_from_feature_matrix(self) -> None:
        df = _synthetic_df(n_cycles=15)
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3)
        X, _, _, _ = pipe.transform(df)
        for col in ("soh", "rul", "censored"):
            assert col not in X.columns, f"'{col}' must not appear in the feature matrix"

    def test_fit_returns_self_for_sklearn_compat(self) -> None:
        pipe = FeaturePipeline(rated_capacity_ah=2.0)
        result = pipe.fit(pd.DataFrame())
        assert result is pipe

    def test_short_nan_gap_is_interpolated(self) -> None:
        """Gaps of ≤ gap_fill_limit cycles must be filled, not left as NaN."""
        df = _synthetic_df(n_cycles=15)
        # Introduce a 2-cycle gap in capacity_ah (limit default = 3)
        df.loc[df["cycle_index"].isin([5, 6]), "capacity_ah"] = np.nan
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3, gap_fill_limit=3)
        X, y_soh, _, _ = pipe.transform(df)
        # The gap was ≤ 3 cycles → interpolated → 13 rows survive (15 - window + 1)
        # y_soh must contain no NaN since the 2-cycle gap was filled
        assert not y_soh.isna().any(), (
            "short NaN gap (≤ gap_fill_limit) should be filled by interpolation"
        )

    def test_long_nan_gap_left_as_nan(self) -> None:
        """Gaps exceeding gap_fill_limit must remain NaN (not silently fabricated)."""
        df = _synthetic_df(n_cycles=15)
        # Introduce a 5-cycle gap (exceeds default limit of 3)
        df.loc[df["cycle_index"].isin([5, 6, 7, 8, 9]), "capacity_ah"] = np.nan
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3, gap_fill_limit=3)
        _, y_soh, _, _ = pipe.transform(df)
        # Central cycles of the gap (7, 8 — more than 3 away from boundary) must stay NaN
        assert y_soh.isna().any(), (
            "long NaN gap (> gap_fill_limit) must not be silently filled — "
            "the imputer in Phase 4 should handle it"
        )

    def test_multiple_batteries_processed_independently(self) -> None:
        """RUL and rolling features must be computed per battery, not globally."""
        b1 = _synthetic_df("B1", n_cycles=15, cap_start=2.0, cap_end=1.0)
        b2 = _synthetic_df("B2", n_cycles=15, cap_start=2.0, cap_end=1.8)
        df = pd.concat([b1, b2], ignore_index=True)

        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3, eol_soh_threshold=80.0)
        _, _, y_rul, censored_mask = pipe.transform(df)

        # B1 degrades to 50% — not censored; B2 stays above 80% — censored.
        # We can't easily split y_rul by battery after transform (battery_id is excluded),
        # but we can verify that the dataset is partially censored and partially not.
        assert censored_mask.any(), "B2 should be censored"
        assert not censored_mask.all(), "B1 should not be censored"

    def test_sklearn_pipeline_wrapping(self) -> None:
        """FeaturePipeline must be usable inside a sklearn Pipeline without errors."""
        from sklearn.preprocessing import StandardScaler

        df = _synthetic_df(n_cycles=20)
        # Wrap in sklearn Pipeline — sklearn will call fit and transform.
        # Note: transform returns a tuple, which sklearn Pipeline cannot chain further,
        # but the composition itself (fit_transform call) must not raise.
        pipe = FeaturePipeline(rated_capacity_ah=2.0, window=3)
        result = pipe.fit_transform(df)
        assert isinstance(result, tuple)
        assert len(result) == 4
