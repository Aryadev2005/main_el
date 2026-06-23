"""Abstract base class for all RIABMS battery regressors.

Every concrete model (SoH, RUL) inherits from :class:`BatteryRegressor`.  The
base class owns serialisation / deserialisation so all subclasses behave
consistently at inference time and raise a clear error when the feature vector
doesn't match what the model was trained on.
"""

from __future__ import annotations

import datetime
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

try:
    import xgboost as _xgboost

    _XGBOOST_VERSION: str | None = _xgboost.__version__
except Exception:  # noqa: BLE001 — missing libomp.dylib or not installed
    _XGBOOST_VERSION = None

from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

# Keys that must always be present in a saved metadata dict.
_REQUIRED_META_KEYS = {"feature_names", "training_date", "library_versions"}


class BatteryRegressor(ABC):
    """Sklearn-compatible wrapper with save/load and feature-name validation.

    Subclasses must implement :meth:`_build_estimator` (which returns an
    sklearn-compatible estimator) and can override :meth:`fit` if additional
    logic is needed.  :meth:`predict`, :meth:`save`, and :meth:`load` are
    provided here and should not normally be overridden.

    Args:
        training_data_sources: Names of datasets used for training (e.g.
            ``["nasa_pcoe", "oxford"]``).  Stored in saved metadata so a
            loaded model can report its provenance.
    """

    def __init__(self, training_data_sources: list[str] | None = None) -> None:
        self.training_data_sources: list[str] = training_data_sources or []
        self._estimator: Any = None
        self._feature_names: list[str] = []
        self._metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _build_estimator(self) -> Any:
        """Return an untrained sklearn-compatible estimator (or Pipeline)."""

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> "BatteryRegressor":
        """Fit the model and record feature names for inference-time validation.

        Args:
            X: Feature matrix (DataFrame so column names are preserved).
            y: Target series aligned with X.
            **kwargs: Passed through to the underlying estimator's ``fit``.

        Returns:
            self (for method chaining).
        """
        if self._estimator is None:
            self._estimator = self._build_estimator()

        self._feature_names = list(X.columns)
        self._estimator.fit(X, y, **kwargs)

        self._metadata = {
            "feature_names": self._feature_names,
            "training_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "training_data_sources": self.training_data_sources,
            "library_versions": {
                "sklearn": sklearn.__version__,
                "xgboost": _XGBOOST_VERSION,
                "joblib": joblib.__version__,
            },
            "model_class": type(self).__name__,
        }
        logger.info(
            "%s fitted on %d samples, %d features",
            type(self).__name__,
            len(X),
            len(self._feature_names),
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predictions, raising a clear error on feature mismatch.

        A mismatched feature vector is one of the most common silent failure
        modes at inference time — e.g. a new pipeline version added a column
        and the stale loaded model silently predicts on shifted indices.  We
        raise explicitly rather than letting sklearn produce garbage output.

        Args:
            X: Feature matrix.  Must have the same columns (in the same order)
               as the training data.

        Returns:
            1-D numpy array of predictions.

        Raises:
            RuntimeError: If the model has not been fitted yet.
            ValueError: If X columns don't match the training feature names.
        """
        self._check_is_fitted()
        self._validate_features(X)
        return self._estimator.predict(X[self._feature_names])

    def save(self, path: Path) -> None:
        """Serialise the fitted model + metadata to *path* using joblib.

        Saves two files:
        * ``<path>`` — the fitted sklearn estimator (joblib compressed).
        * ``<path>.meta.joblib`` — the metadata dict (provenance, versions, …).

        Args:
            path: Destination file path (e.g. ``models/pretrained/soh_v1.joblib``).
                Parent directories are created if absent.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        self._check_is_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta_path = path.with_suffix(".meta.joblib")

        joblib.dump(self._estimator, path, compress=3)
        joblib.dump(self._metadata, meta_path)
        logger.info("Saved %s → %s (+ %s)", type(self).__name__, path, meta_path.name)

    @classmethod
    def load(cls, path: Path) -> "BatteryRegressor":
        """Load a previously saved model and its metadata.

        Args:
            path: Path to the joblib file written by :meth:`save`.

        Returns:
            A new instance of this class with the loaded estimator and metadata.

        Raises:
            FileNotFoundError: If *path* or the companion ``.meta.joblib`` file
                is absent.
        """
        path = Path(path)
        meta_path = path.with_suffix(".meta.joblib")

        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")

        instance = cls.__new__(cls)
        BatteryRegressor.__init__(instance)
        instance._estimator = joblib.load(path)
        instance._metadata = joblib.load(meta_path)
        instance._feature_names = instance._metadata.get("feature_names", [])
        instance.training_data_sources = instance._metadata.get("training_data_sources", [])

        logger.info(
            "Loaded %s from %s (trained %s, features: %d)",
            cls.__name__,
            path,
            instance._metadata.get("training_date", "unknown"),
            len(instance._feature_names),
        )
        return instance

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_is_fitted(self) -> None:
        if self._estimator is None or not self._feature_names:
            raise RuntimeError(
                f"{type(self).__name__} has not been fitted. Call fit() first."
            )

    def _validate_features(self, X: pd.DataFrame) -> None:
        """Raise ValueError if X columns don't match training feature names."""
        actual = list(X.columns)
        expected = self._feature_names
        if actual == expected:
            return
        extra = sorted(set(actual) - set(expected))
        missing = sorted(set(expected) - set(actual))
        msg_parts = []
        if missing:
            msg_parts.append(f"missing columns: {missing}")
        if extra:
            msg_parts.append(f"unexpected columns: {extra}")
        raise ValueError(
            f"{type(self).__name__}.predict(): feature mismatch — "
            + "; ".join(msg_parts)
            + f". Expected {len(expected)} features trained on "
            + (self._metadata.get("training_date", "unknown date") + ".")
        )

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)
