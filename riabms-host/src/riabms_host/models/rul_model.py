"""Remaining-Useful-Life regressor with censoring-aware training.

Known simplification
--------------------
Right-censored rows (batteries that never crossed the EOL SoH threshold in
the training data) are dropped in the default training path (``drop_censored``).
Dropping censored rows biases the model toward faster-degrading batteries and
underestimates RUL for batteries that may still have long life remaining.

A statistically correct approach requires survival analysis methods (e.g.
Kaplan-Meier estimation, Cox regression, or a neural network with a
log-partial-likelihood loss).  The ``lifelines`` library supports this but adds
significant complexity and is out of scope for the initial version — a
clearly-marked stub is left below.  If you want a proper survival model:
1. Install ``lifelines``.
2. Replace the ``_fit_survival`` stub with a ``WeibullAFTFitter`` or
   ``CoxPHFitter`` that accepts ``duration_col`` and ``event_observed_col``.
3. Update ``predict`` to call ``lifelines``' ``predict_median`` or
   ``predict_expectation`` instead of sklearn's ``predict``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from riabms_host.models.base import BatteryRegressor
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)


class RULRegressor(BatteryRegressor):
    """Predict Remaining-Useful-Life (cycles) from cycle-level features.

    Two training paths are supported; select with ``drop_censored``:

    * ``drop_censored=True`` (default): censored rows are excluded before fitting.
      Simple, widely used, but biased for batteries with very long life — see
      module docstring for the full caveat.
    * ``drop_censored=False``: censored rows are passed to the estimator as-is
      with their NaN RUL values.  The ``SimpleImputer(strategy="median")`` will
      fill these NaN values with the median RUL from non-censored training rows.
      This is a rough approximation and not statistically correct; it is provided
      only as a non-crashing fallback.

    Args:
        estimator: Sklearn-compatible regressor.  Defaults to
            ``RandomForestRegressor(n_estimators=200, random_state=42)``.
        drop_censored: If True, censored rows (``y.isna()``) are dropped before
            fitting.  See module docstring for trade-offs.
        training_data_sources: Dataset names stored in model metadata.
        n_jobs: Passed to the default RandomForestRegressor when no custom
            estimator is provided.
    """

    def __init__(
        self,
        estimator: Any = None,
        drop_censored: bool = True,
        training_data_sources: list[str] | None = None,
        n_jobs: int = -1,
    ) -> None:
        super().__init__(training_data_sources=training_data_sources)
        self._user_estimator = estimator
        self.drop_censored = drop_censored
        self._n_jobs = n_jobs

    def _build_estimator(self) -> Pipeline:
        base = self._user_estimator or RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=self._n_jobs
        )
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", base),
            ]
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        censored_mask: pd.Series | None = None,
        **kwargs,
    ) -> "RULRegressor":
        """Fit the RUL regressor, optionally dropping censored rows first.

        Args:
            X: Feature matrix.
            y: RUL target (NaN for censored rows).
            censored_mask: Boolean Series; True rows are censored (optional —
                if not provided, rows where ``y.isna()`` are treated as censored).
            **kwargs: Passed to the underlying estimator's ``fit``.

        Returns:
            self.
        """
        if censored_mask is None:
            censored_mask = y.isna()

        if self.drop_censored:
            keep = ~censored_mask
            n_dropped = int(censored_mask.sum())
            if n_dropped:
                logger.info(
                    "RULRegressor.fit: dropping %d censored rows (%.1f%% of data). "
                    "See module docstring — this biases the model toward observed EOL batteries.",
                    n_dropped,
                    100 * n_dropped / len(y),
                )
            X = X[keep]
            y = y[keep]

        return super().fit(X, y, **kwargs)

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series,
        censored_mask: pd.Series | None = None,
        n_splits: int = 5,
    ) -> dict[str, list[float]]:
        """Evaluate via GroupKFold on non-censored rows only.

        Censored rows are excluded from both the training folds AND the test
        folds, because we cannot compute a ground-truth error for a row whose
        true RUL is unknown.

        See :meth:`~riabms_host.models.soh_model.SoHRegressor.cross_validate`
        for the rationale behind GroupKFold vs standard KFold.

        Args:
            X: Feature matrix.
            y: RUL target.
            groups: Battery IDs (one per row).
            censored_mask: Boolean Series for censored rows; derived from
                ``y.isna()`` if not provided.
            n_splits: Number of folds.

        Returns:
            Dict with ``"mae"``, ``"rmse"``, ``"r2"`` lists (one value per fold).
        """
        if censored_mask is None:
            censored_mask = y.isna()

        keep = ~censored_mask
        X, y, groups = X[keep], y[keep], groups[keep]

        n_unique = groups.nunique()
        if n_splits > n_unique:
            logger.warning(
                "n_splits=%d > unique batteries=%d; reducing to %d",
                n_splits, n_unique, n_unique,
            )
            n_splits = n_unique

        gkf = GroupKFold(n_splits=n_splits)
        mae_scores: list[float] = []
        rmse_scores: list[float] = []
        r2_scores: list[float] = []

        for fold_idx, (train_idx, test_idx) in enumerate(
            gkf.split(X, y, groups=groups)
        ):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            test_batteries = groups.iloc[test_idx].unique()

            estimator = self._build_estimator()
            estimator.fit(X_tr, y_tr)
            y_pred = estimator.predict(X_te)

            mae = mean_absolute_error(y_te, y_pred)
            rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
            r2 = r2_score(y_te, y_pred)

            mae_scores.append(mae)
            rmse_scores.append(rmse)
            r2_scores.append(r2)

            logger.info(
                "Fold %d | test batteries=%s | MAE=%.1f  RMSE=%.1f  R²=%.4f",
                fold_idx + 1,
                list(test_batteries),
                mae,
                rmse,
                r2,
            )

        return {"mae": mae_scores, "rmse": rmse_scores, "r2": r2_scores}

    # ------------------------------------------------------------------
    # Survival analysis stub (stretch goal)
    # ------------------------------------------------------------------

    def _fit_survival(self, X: pd.DataFrame, y: pd.Series, censored_mask: pd.Series) -> None:
        """Placeholder for a proper survival-analysis fit using ``lifelines``.

        A statistically correct RUL model on right-censored data requires
        survival regression (e.g. Weibull AFT or Cox PH model).  The ``lifelines``
        library provides these, but integrating it requires:
        - Redefining the target as ``(duration, event_observed)`` pairs rather
          than a single ``rul`` value.
        - Replacing sklearn's ``predict`` with ``predict_median`` or
          ``predict_expectation``.
        - Updating the cross-validation loop to compute the concordance index
          (C-index) rather than RMSE/R².

        This is intentionally left as a TODO; the current implementation
        (``drop_censored=True``) is adequate for the initial prototype scope.

        Raises:
            NotImplementedError: Always — this is a marked stretch-goal stub.
        """
        raise NotImplementedError(
            "Survival-analysis RUL fitting is a stretch goal and not yet implemented. "
            "Use drop_censored=True (default) for the standard regressor path. "
            "To implement: install lifelines and replace this method with a "
            "WeibullAFTFitter or CoxPHFitter that accepts duration_col and "
            "event_observed_col columns."
        )
