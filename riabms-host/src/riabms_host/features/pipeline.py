"""Feature pipeline that transforms tidy cycle data into an ML-ready matrix.

The :class:`FeaturePipeline` is sklearn-compatible (``fit`` / ``transform``) so
it can be composed with a model in a :class:`sklearn.pipeline.Pipeline`.  Its
``transform`` method returns a four-element tuple rather than a bare array so
that censored RUL rows are never silently mixed with uncensored ones.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from riabms_host.features.electrochemical import (
    compute_impedance_features,
    compute_rul_labels,
    compute_soh,
)
from riabms_host.features.time_series import cycle_to_cycle_delta, rolling_features
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

# Columns that are labels or metadata — excluded from the feature matrix X.
_LABEL_COLS = {"soh", "rul", "censored"}
_META_COLS = {"battery_id", "cycle_index", "cycle_type", "datetime"}


class FeaturePipeline(BaseEstimator, TransformerMixin):
    """Transform tidy cycle-level data into ``(X, y_soh, y_rul, censored_mask)``.

    Chain of operations applied in :meth:`transform`:

    1. Sort rows by ``(battery_id, cycle_index)``.
    2. Interpolate short NaN gaps (≤ ``gap_fill_limit`` cycles) per column per
       battery using linear interpolation.  Gaps longer than the limit are left
       as NaN for the imputer in Phase 4 — long gaps are **not** silently filled
       to avoid fabricating trend data.
    3. :func:`~riabms_host.features.electrochemical.compute_soh` — adds ``soh``.
    4. :func:`~riabms_host.features.electrochemical.compute_impedance_features` per
       battery — adds ``total_impedance_ohm`` and ``impedance_growth_cumulative``.
    5. :func:`~riabms_host.features.time_series.rolling_features` — adds rolling
       mean / std / slope for capacity and impedance.
    6. :func:`~riabms_host.features.time_series.cycle_to_cycle_delta` — adds
       first-difference columns.
    7. Drop rows where any rolling-mean column is NaN (insufficient history for
       the rolling window — these rows would have an undefined feature vector).
    8. :func:`~riabms_host.features.electrochemical.compute_rul_labels` — adds
       ``rul`` and ``censored``.
    9. Split into ``X`` (features), ``y_soh``, ``y_rul``, ``censored_mask``.

    Args:
        rated_capacity_ah: Nameplate (begin-of-life) capacity of the cell in Ah.
            This is the reference value used to compute SoH.  See
            :func:`~riabms_host.features.electrochemical.compute_soh` for the
            exact assumption.
        window: Rolling window size (number of past cycles, inclusive of
            current).  Rows with fewer than *window* prior cycles are dropped.
            Defaults to 5.
        eol_soh_threshold: SoH percentage below which the cell is considered
            to have reached End-of-Life for RUL labelling.  Defaults to 80.0.
        gap_fill_limit: Maximum number of consecutive NaN cycles to fill with
            linear interpolation.  Gaps longer than this limit are left as NaN
            (Phase 4 imputer handles them).  Defaults to 3.
    """

    def __init__(
        self,
        rated_capacity_ah: float,
        window: int = 5,
        eol_soh_threshold: float = 80.0,
        gap_fill_limit: int = 3,
    ) -> None:
        self.rated_capacity_ah = rated_capacity_ah
        self.window = window
        self.eol_soh_threshold = eol_soh_threshold
        self.gap_fill_limit = gap_fill_limit

    # ------------------------------------------------------------------
    # sklearn interface
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y=None) -> "FeaturePipeline":
        """No-op: all transformation parameters are set at construction time.

        Exists so this transformer can be placed inside a
        :class:`sklearn.pipeline.Pipeline` alongside estimators that require a
        ``fit`` call.
        """
        return self

    def transform(
        self, X: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """Apply the feature engineering chain to *X*.

        Args:
            X: Tidy cycle-level DataFrame with at least ``battery_id``,
                ``cycle_index``, ``capacity_ah``, ``re_ohm``, and ``rct_ohm``
                columns.  Additional columns (e.g. ``cycle_type``, ``datetime``)
                are carried through but excluded from the returned feature matrix.

        Returns:
            Tuple ``(X_features, y_soh, y_rul, censored_mask)`` where:

            * ``X_features`` — feature DataFrame (one row per surviving cycle).
            * ``y_soh`` — SoH (%) aligned to ``X_features``.
            * ``y_rul`` — RUL (cycles) aligned to ``X_features``; NaN for
              censored rows.
            * ``censored_mask`` — boolean Series; True when the battery's EOL
              was not observed in the data.
        """
        df = X.copy().sort_values(["battery_id", "cycle_index"]).reset_index(drop=True)

        # Step 2: interpolate short gaps per battery per column.
        _interp_cols = [c for c in ("capacity_ah", "re_ohm", "rct_ohm") if c in df.columns]
        for col in _interp_cols:
            df[col] = df.groupby("battery_id")[col].transform(
                lambda s: s.interpolate(method="linear", limit=self.gap_fill_limit)
            )

        # Step 3: SoH.
        if "capacity_ah" not in df.columns:
            raise KeyError("FeaturePipeline.transform: input must contain 'capacity_ah'")
        df["soh"] = compute_soh(df["capacity_ah"], self.rated_capacity_ah)

        # Step 4: impedance features per battery.
        total_imp_parts: list[pd.Series] = []
        imp_growth_parts: list[pd.Series] = []
        for _, group in df.groupby("battery_id", sort=False):
            sorted_group = group.sort_values("cycle_index")
            if "re_ohm" in df.columns and "rct_ohm" in df.columns:
                feats = compute_impedance_features(
                    sorted_group["re_ohm"], sorted_group["rct_ohm"]
                )
                total_imp_parts.append(
                    pd.Series(feats["total_impedance_ohm"].to_numpy(), index=sorted_group.index)
                )
                imp_growth_parts.append(
                    pd.Series(feats["impedance_growth_rate"].to_numpy(), index=sorted_group.index)
                )

        if total_imp_parts:
            df["total_impedance_ohm"] = pd.concat(total_imp_parts).reindex(df.index)
            df["impedance_growth_cumulative"] = pd.concat(imp_growth_parts).reindex(df.index)

        # Step 5: rolling features.
        df = rolling_features(df, self.window)

        # Step 6: cycle-to-cycle deltas.
        df = cycle_to_cycle_delta(df)

        # Step 7: drop only the first (window-1) rows per battery — these have fewer
        # than `window` prior cycles and are structurally unusable regardless of NaN.
        # Rows where a mid-series gap produced NaN rolling features are KEPT so that
        # the Phase 4 imputer can see and handle them; never silently discard them here.
        row_num = df.groupby("battery_id", sort=False).cumcount()
        before = len(df)
        df = df[row_num >= self.window - 1].reset_index(drop=True)
        dropped = before - len(df)
        if dropped:
            logger.debug(
                "FeaturePipeline: dropped %d row(s) with insufficient rolling history (window=%d)",
                dropped,
                self.window,
            )

        # Step 8: RUL labels.
        df = compute_rul_labels(df, self.eol_soh_threshold)

        # Step 9: split into features and labels.
        exclude = _LABEL_COLS | _META_COLS
        feature_cols = [c for c in df.columns if c not in exclude]

        X_features = df[feature_cols].reset_index(drop=True)
        y_soh = df["soh"].reset_index(drop=True)
        y_rul = df["rul"].reset_index(drop=True)
        censored_mask = df["censored"].reset_index(drop=True)

        logger.debug(
            "FeaturePipeline.transform: %d cycles → %d feature rows, %d features",
            len(X),
            len(X_features),
            len(feature_cols),
        )
        return X_features, y_soh, y_rul, censored_mask
