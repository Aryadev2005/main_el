"""Fine-tuning utilities for adapting pretrained models to real hardware telemetry.

Limitation — this is NOT true online learning
----------------------------------------------
The standard sklearn regressors (RandomForest, GradientBoosting) do not support
incremental / online learning.  True online learning would update the model
weights on each new sample without revisiting old data.  What we do here is:

1. For estimators that DO support ``partial_fit`` (e.g. ``SGDRegressor``,
   ``MLPRegressor``, ``PassiveAggressiveRegressor``): call ``partial_fit`` on
   the new telemetry data only.  This is approximate online learning — it avoids
   catastrophic forgetting only for certain convex models.

2. For all other estimators (RandomForest, etc.): retrain from scratch on the
   UNION of (a) a stored sample of original training data and (b) the new
   telemetry, with higher sample weights for the telemetry rows.  This is full
   retraining with recency bias, not online learning.  It requires storing a
   representative sample of the original data.

The pretrained directory is never overwritten; fine-tuned models go into
``models/finetuned/`` with an incrementing version number.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

_FINETUNED_DIR = Path("models/finetuned")

# Weight multiplier applied to real-hardware telemetry rows vs public-data rows.
_TELEMETRY_WEIGHT_MULTIPLIER = 5.0


def _next_version(finetuned_dir: Path, stem: str) -> int:
    """Return the next available version integer for *stem* in *finetuned_dir*."""
    existing = list(finetuned_dir.glob(f"{stem}_v*.joblib"))
    versions = []
    for p in existing:
        m = re.search(r"_v(\d+)\.joblib$", p.name)
        if m:
            versions.append(int(m.group(1)))
    return (max(versions) + 1) if versions else 1


def finetune_with_telemetry(
    pretrained_model_path: Path | str,
    new_data: pd.DataFrame,
    y_col: str,
    original_sample: pd.DataFrame | None = None,
    finetuned_dir: Path | str = _FINETUNED_DIR,
    telemetry_weight: float = _TELEMETRY_WEIGHT_MULTIPLIER,
) -> object:
    """Adapt a pretrained model to new real-hardware telemetry.

    **Not true online learning** — see module docstring for the full explanation.

    For estimators that support ``partial_fit`` (sklearn linear models): the
    inner estimator is updated incrementally on the new telemetry only.

    For all other estimators (RandomForest, GradientBoosting, XGBoost): the model
    is retrained from scratch on ``original_sample UNION new_data``.  Telemetry
    rows receive ``sample_weight = telemetry_weight × 1.0`` vs ``1.0`` for the
    original data rows.  This causes the optimizer to prioritise fitting the real
    hardware behaviour over the public dataset distribution.

    Args:
        pretrained_model_path: Path to the ``joblib`` file saved by
            :meth:`~riabms_host.models.base.BatteryRegressor.save`.
        new_data: DataFrame of new telemetry cycles.  Must contain ALL feature
            columns that were used during original training (in any order) plus
            a ``y_col`` target column.
        y_col: Name of the target column in *new_data*.
        original_sample: Optional representative sample of the original public
            training data, used only for the full-retrain path.  If ``None``,
            full retraining falls back to fitting on *new_data* alone (less
            stable; a warning is logged).
        finetuned_dir: Directory for the output fine-tuned model.  Defaults to
            ``models/finetuned/``.  The pretrained directory is **never**
            written to.
        telemetry_weight: Multiplier applied to new-data sample weights.
            Default 5× makes each telemetry cycle count as 5 original-data
            cycles in the loss.

    Returns:
        The fine-tuned sklearn estimator (also saved to disk alongside its
        updated metadata).

    Raises:
        FileNotFoundError: If *pretrained_model_path* does not exist.
        ValueError: If *new_data* is missing any feature columns the model was
            trained on, or if *y_col* is absent.  Raised before any fitting
            begins so no partial state is written.
    """
    pretrained_model_path = Path(pretrained_model_path)
    finetuned_dir = Path(finetuned_dir)
    meta_path = pretrained_model_path.with_suffix(".meta.joblib")

    if not pretrained_model_path.exists():
        raise FileNotFoundError(f"Pretrained model not found: {pretrained_model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Pretrained metadata not found: {meta_path}")

    estimator = joblib.load(pretrained_model_path)
    meta: dict = joblib.load(meta_path)
    feature_names: list[str] = meta.get("feature_names", [])

    # Validate feature columns BEFORE doing any work — fail fast with a clear message.
    missing = sorted(set(feature_names) - set(new_data.columns))
    if missing:
        raise ValueError(
            f"finetune_with_telemetry: new_data is missing required feature "
            f"columns: {missing}.  The pretrained model expects {len(feature_names)} "
            f"features trained on {meta.get('training_date', 'unknown date')}."
        )
    if y_col not in new_data.columns:
        raise ValueError(
            f"finetune_with_telemetry: y_col='{y_col}' not found in new_data. "
            f"Available columns: {list(new_data.columns)}"
        )

    X_new = new_data[feature_names]
    y_new = new_data[y_col]

    # Determine whether the inner estimator supports partial_fit.
    inner_step = (
        estimator.named_steps.get("model")
        if hasattr(estimator, "named_steps")
        else estimator
    )

    if inner_step is not None and hasattr(inner_step, "partial_fit"):
        logger.info(
            "finetune_with_telemetry: estimator supports partial_fit — "
            "updating incrementally on %d telemetry samples.",
            len(X_new),
        )
        # For a Pipeline: transform X through all preprocessing steps, then partial_fit.
        if hasattr(estimator, "named_steps"):
            X_transformed = estimator[:-1].transform(X_new)
            inner_step.partial_fit(X_transformed, y_new)
        else:
            inner_step.partial_fit(X_new, y_new)

    else:
        # Full retrain on union of original + new data with sample weights.
        if original_sample is not None:
            X_orig = original_sample[feature_names]
            y_orig = original_sample[y_col]
            X_all = pd.concat([X_orig, X_new], ignore_index=True)
            y_all = pd.concat([y_orig, y_new], ignore_index=True)
            weights = np.concatenate([
                np.ones(len(X_orig)),
                np.full(len(X_new), telemetry_weight),
            ])
            logger.info(
                "finetune_with_telemetry: retraining on %d original + %d telemetry "
                "samples (telemetry weight=%.1f×). This is full retraining, not "
                "online learning — all public-data rows are revisited.",
                len(X_orig),
                len(X_new),
                telemetry_weight,
            )
        else:
            X_all, y_all = X_new, y_new
            weights = np.full(len(X_new), telemetry_weight)
            logger.warning(
                "finetune_with_telemetry: no original_sample provided — retraining "
                "on telemetry alone (%d samples). This may catastrophically forget "
                "behaviour learned from public data.",
                len(X_new),
            )

        # Re-fit the full pipeline (imputer + scaler also refit on new distribution).
        fit_params = {}
        if hasattr(estimator, "named_steps"):
            fit_params["model__sample_weight"] = weights
        estimator.fit(X_all, y_all, **fit_params)

    # Build output path with incremented version number.
    finetuned_dir.mkdir(parents=True, exist_ok=True)
    stem = pretrained_model_path.stem
    version = _next_version(finetuned_dir, stem)
    out_path = finetuned_dir / f"{stem}_v{version}.joblib"

    updated_meta = dict(meta)
    updated_meta["finetuned_date"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    updated_meta["finetuned_samples"] = len(X_new)
    updated_meta["pretrained_source"] = str(pretrained_model_path)

    joblib.dump(estimator, out_path, compress=3)
    joblib.dump(updated_meta, out_path.with_suffix(".meta.joblib"))
    logger.info(
        "Fine-tuned model saved → %s (v%d, pretrained: %s)",
        out_path,
        version,
        pretrained_model_path.name,
    )
    return estimator
