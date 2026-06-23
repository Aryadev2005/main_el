"""State-of-Health regressor with battery-grouped cross-validation.

Design notes
------------
* The estimator is swappable via the ``estimator`` constructor arg so the same
  class can wrap RandomForest, GradientBoosting, or XGBoost without rewriting.
* Cross-validation uses GroupKFold grouped by battery_id, NOT random KFold.
  Splitting randomly across cycles from the same battery leaks information
  because consecutive cycles are highly autocorrelated: a model trained on
  cycle 100 of battery B5 will trivially "predict" cycle 101 of B5 because
  they are nearly identical.  GroupKFold ensures each fold's test set contains
  only batteries that were completely absent from that fold's training set —
  this is the only honest evaluation for cycle-level battery data.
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


class SoHRegressor(BatteryRegressor):
    """Predict battery State-of-Health (%) from cycle-level features.

    Pipeline: SimpleImputer (median) → StandardScaler → *estimator*.

    The imputer handles long-gap NaN values that the Phase 3 feature pipeline
    deliberately leaves uninterpolated — the model layer is the right place to
    handle them because imputation strategy is a modelling decision, not a data
    cleaning decision.

    Args:
        estimator: Any sklearn-compatible regressor.  Defaults to
            ``RandomForestRegressor(n_estimators=200, random_state=42)``.
            Pass a ``GradientBoostingRegressor`` or ``XGBRegressor`` to swap
            without changing any other code.
        training_data_sources: Dataset names logged in model metadata.
        n_jobs: Passed to the default RandomForestRegressor when no custom
            estimator is provided.  Ignored if *estimator* is supplied.
    """

    def __init__(
        self,
        estimator: Any = None,
        training_data_sources: list[str] | None = None,
        n_jobs: int = -1,
    ) -> None:
        super().__init__(training_data_sources=training_data_sources)
        self._user_estimator = estimator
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

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series,
        n_splits: int = 5,
    ) -> dict[str, list[float]]:
        """Evaluate via GroupKFold — each fold tests on held-out battery IDs.

        Why GroupKFold instead of KFold
        --------------------------------
        Battery degradation is a time series: cycle N and cycle N+1 from the
        same battery are nearly identical.  A standard KFold randomly assigns
        these correlated rows to train and test, so the model effectively
        "memorises" local trends within a battery and reports inflated accuracy.
        GroupKFold keeps all cycles from any one battery on the same side of the
        fold boundary — the test set contains only batteries the model has never
        seen — which mirrors the deployment scenario (predict SoH on a new cell
        never measured during training).

        Args:
            X: Feature matrix (DataFrame).
            y: SoH target aligned with X.
            groups: Battery IDs aligned with X (one per row).
            n_splits: Number of folds.  Effective upper bound is the number of
                unique battery IDs.

        Returns:
            Dict with keys ``"mae"``, ``"rmse"``, ``"r2"`` each mapping to a
            list of per-fold values.
        """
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
                "Fold %d | test batteries=%s | MAE=%.3f  RMSE=%.3f  R²=%.4f",
                fold_idx + 1,
                list(test_batteries),
                mae,
                rmse,
                r2,
            )

        return {"mae": mae_scores, "rmse": rmse_scores, "r2": r2_scores}
