"""Time-series feature functions for battery cycle-level DataFrames.

Functions here operate **per battery** and enforce backward-only windows so
that no future cycle data leaks into a past row's feature vector — a common
source of optimistic bias in time-series ML.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

# Columns eligible for rolling stats when present in the input DataFrame.
_ROLLABLE_COLS = ("capacity_ah", "total_impedance_ohm")
# Columns eligible for first-difference features when present.
_DELTA_COLS = ("capacity_ah", "total_impedance_ohm")


def _slope(x: np.ndarray) -> float:
    """OLS slope of *x* against position indices, ignoring NaN."""
    mask = ~np.isnan(x)
    if mask.sum() < 2:
        return np.nan
    t = np.arange(len(x), dtype=float)
    return float(np.polyfit(t[mask], x[mask], 1)[0])


def rolling_features(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Add backward-only rolling statistics per battery and per eligible column.

    For each column in ``("capacity_ah", "total_impedance_ohm")`` that exists
    in *df*, three rolling features are appended:

    * ``{col}_rolling_mean`` — rolling mean over the last *window* cycles.
    * ``{col}_rolling_std``  — rolling standard deviation.
    * ``{col}_rolling_slope`` — OLS slope of the column against cycle position
      within the window (captures degradation trend direction and magnitude).

    All three use ``min_periods=window`` so rows with fewer than *window* prior
    cycles receive NaN.  The pipeline drops these rows explicitly — see
    :class:`~riabms_host.features.pipeline.FeaturePipeline`.

    **No future leakage**: pandas :meth:`~pandas.core.window.rolling.Rolling`
    with the default ``closed="left"`` / right-anchored window only includes
    the current row and ``window - 1`` preceding rows.  Cycles are sorted by
    ``cycle_index`` before applying the window, so the output at row *i* only
    depends on rows with smaller cycle indices.

    Args:
        df: Cycle-level DataFrame with a ``battery_id`` column and at least
            one of the rollable columns listed above.
        window: Number of past cycles (inclusive of current) in each window.
            Must be >= 2 (a window of 1 produces trivially constant mean/std/slope).

    Returns:
        Copy of *df* with rolling feature columns appended.

    Raises:
        ValueError: If *window* < 2.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")

    result = df.copy()
    cols = [c for c in _ROLLABLE_COLS if c in df.columns]

    for battery_id, group in df.groupby("battery_id", sort=False):
        sorted_idx = group.sort_values("cycle_index").index
        for col in cols:
            s = df.loc[sorted_idx, col]
            r = s.rolling(window, min_periods=window)
            result.loc[sorted_idx, f"{col}_rolling_mean"] = r.mean().to_numpy()
            result.loc[sorted_idx, f"{col}_rolling_std"] = r.std().to_numpy()
            result.loc[sorted_idx, f"{col}_rolling_slope"] = (
                s.rolling(window, min_periods=window).apply(_slope, raw=True).to_numpy()
            )

    return result


def cycle_to_cycle_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Add cycle-to-cycle first-difference features per battery.

    For each eligible column present in *df*, one delta column is appended:

    * ``capacity_fade_rate`` — cycle-over-cycle change in ``capacity_ah``
      (negative means capacity dropped, i.e. the cell is degrading).
    * ``impedance_growth_rate`` — cycle-over-cycle change in
      ``total_impedance_ohm`` (positive means impedance is rising).

    The first cycle per battery has NaN deltas (no prior cycle to diff against).
    When called after :func:`rolling_features` inside
    :class:`~riabms_host.features.pipeline.FeaturePipeline`, these NaN rows are
    removed by the pipeline's insufficient-history filter before they reach the
    model.

    Args:
        df: Cycle-level DataFrame with a ``battery_id`` column.

    Returns:
        Copy of *df* with delta columns appended.
    """
    result = df.copy()

    _col_to_delta = {
        "capacity_ah": "capacity_fade_rate",
        "total_impedance_ohm": "impedance_growth_rate",
    }

    for battery_id, group in df.groupby("battery_id", sort=False):
        sorted_group = group.sort_values("cycle_index")
        for src_col, dst_col in _col_to_delta.items():
            if src_col in df.columns:
                result.loc[sorted_group.index, dst_col] = (
                    sorted_group[src_col].diff().to_numpy()
                )

    return result
