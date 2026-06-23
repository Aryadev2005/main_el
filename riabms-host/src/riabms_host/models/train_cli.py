"""CLI entry-point for training SoH and RUL models on preprocessed data.

Usage
-----
    python -m riabms_host.models.train_cli --target soh \\
        --data data/processed/features.parquet

    python -m riabms_host.models.train_cli --target rul \\
        --data data/processed/features.parquet --n-folds 4

Outputs
-------
* Trained model: ``models/pretrained/<target>_<timestamp>.joblib``
* Metadata:      ``models/pretrained/<target>_<timestamp>.meta.joblib``
* Feature importance plot: ``models/pretrained/<target>_<timestamp>_importance.png``
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend; must precede pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riabms_host.models.rul_model import RULRegressor
from riabms_host.models.soh_model import SoHRegressor
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

_MODEL_DIR = Path("models/pretrained")
_BATTERY_ID_COL = "battery_id"
_SOH_COL = "soh"
_RUL_COL = "rul"
_CENSORED_COL = "censored"


def _print_metrics(label: str, scores: dict[str, list[float]]) -> None:
    mae = scores["mae"]
    rmse = scores["rmse"]
    r2 = scores["r2"]
    print(f"\n{'─'*55}")
    print(f"  {label} — {len(mae)}-fold GroupKFold cross-validation")
    print(f"{'─'*55}")
    print(f"  MAE   per fold : {[round(v, 3) for v in mae]}")
    print(f"  RMSE  per fold : {[round(v, 3) for v in rmse]}")
    print(f"  R²    per fold : {[round(v, 4) for v in r2]}")
    print(f"  MAE   mean±std : {np.mean(mae):.3f} ± {np.std(mae):.3f}")
    print(f"  RMSE  mean±std : {np.mean(rmse):.3f} ± {np.std(rmse):.3f}")
    print(f"  R²    mean±std : {np.mean(r2):.4f} ± {np.std(r2):.4f}")
    print(f"{'─'*55}")


def _honesty_check(scores: dict[str, list[float]], target: str) -> None:
    """Flag suspicious accuracy so the caller can investigate leakage."""
    mean_r2 = float(np.mean(scores["r2"]))
    mean_mae = float(np.mean(scores["mae"]))
    if target == "soh":
        if mean_r2 > 0.999:
            print(
                "\n⚠  WARNING: R² > 0.999 on held-out batteries is suspiciously high.\n"
                "   Possible causes:\n"
                "   • cycle_index leaking directly into rolling features\n"
                "   • capacity_ah and soh are nearly the same after scaling\n"
                "     (soh = capacity_ah / rated * 100, so if capacity_ah is\n"
                "     a feature and there's only one rated capacity, the model\n"
                "     essentially memorises the linear mapping)\n"
                "   Recommendation: remove raw capacity_ah from X and rely\n"
                "   only on rolling/delta features of capacity."
            )
        elif mean_r2 > 0.99:
            print(
                "\n⚠  NOTE: R² > 0.99 — very high.  Inspect whether\n"
                "   capacity_ah or impedance_growth_cumulative appear in X;\n"
                "   these may be near-perfect linear proxies for SoH."
            )
        else:
            print(
                f"\n✓  R²={mean_r2:.4f}, MAE={mean_mae:.3f}% — "
                "looks plausible for battery-level held-out cross-validation."
            )
    else:  # rul
        if mean_r2 > 0.98:
            print(
                "\n⚠  WARNING: RUL R² > 0.98 — very high.  Verify that\n"
                "   cycle_index is not a feature (it directly reveals RUL)."
            )
        elif mean_r2 < 0:
            print(
                "\n⚠  NOTE: Negative R² — the model performs worse than\n"
                "   predicting the mean.  With only a few batteries in GroupKFold\n"
                "   test folds this can happen when one battery has very different\n"
                "   degradation rate from the others.  Not necessarily leakage."
            )
        else:
            print(
                f"\n✓  R²={mean_r2:.4f}, MAE={mean_mae:.1f} cycles — "
                "within expected range for battery-level GroupKFold."
            )


def _save_importance_plot(
    model,
    feature_names: list[str],
    out_path: Path,
    title: str,
) -> None:
    """Save a horizontal bar chart of feature importances to *out_path*."""
    estimator = model._estimator
    inner = None
    if hasattr(estimator, "named_steps"):
        inner = estimator.named_steps.get("model")
    else:
        inner = estimator

    if inner is None or not hasattr(inner, "feature_importances_"):
        logger.warning(
            "Estimator does not expose feature_importances_ — skipping importance plot."
        )
        return

    importances = inner.feature_importances_
    indices = np.argsort(importances)[::-1][:30]  # top 30

    fig, ax = plt.subplots(figsize=(8, max(4, len(indices) * 0.3)))
    ax.barh(
        range(len(indices)),
        importances[indices][::-1],
        color="steelblue",
        edgecolor="white",
    )
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices[::-1]], fontsize=7)
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Feature importance plot saved → %s", out_path)


def _load_data(data_path: Path) -> pd.DataFrame:
    suffix = data_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(data_path)
    elif suffix == ".csv":
        return pd.read_csv(data_path)
    else:
        raise ValueError(f"Unsupported data format: {suffix}. Use .parquet or .csv.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m riabms_host.models.train_cli",
        description="Train and cross-validate a SoH or RUL model.",
    )
    parser.add_argument(
        "--target",
        choices=["soh", "rul"],
        required=True,
        help="Which target to model.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to feature matrix (Parquet or CSV). Must contain battery_id, "
             "soh (or rul), and feature columns.",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of GroupKFold splits (default: 5).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of trees in RandomForestRegressor (default: 200).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_MODEL_DIR,
        help=f"Directory to save model files (default: {_MODEL_DIR}).",
    )
    args = parser.parse_args(argv)

    # ── Load data ────────────────────────────────────────────────────────────
    print(f"\nLoading data from {args.data} …")
    if not args.data.exists():
        print(f"ERROR: data file not found: {args.data}", file=sys.stderr)
        sys.exit(1)

    df = _load_data(args.data)
    print(f"Loaded {len(df)} rows × {df.shape[1]} cols")
    print(f"Batteries: {sorted(df[_BATTERY_ID_COL].unique())}")

    # ── Feature / label split ─────────────────────────────────────────────
    meta_and_label_cols = {
        _BATTERY_ID_COL, _SOH_COL, _RUL_COL, _CENSORED_COL,
        "cycle_index", "cycle_type", "datetime",
    }
    feature_cols = [c for c in df.columns if c not in meta_and_label_cols]

    if args.target == "soh":
        if _SOH_COL not in df.columns:
            print(f"ERROR: '{_SOH_COL}' column not found in data.", file=sys.stderr)
            sys.exit(1)
        y = df[_SOH_COL].dropna()
        X = df.loc[y.index, feature_cols]
        groups = df.loc[y.index, _BATTERY_ID_COL]
    else:
        if _RUL_COL not in df.columns:
            print(f"ERROR: '{_RUL_COL}' column not found in data.", file=sys.stderr)
            sys.exit(1)
        y = df[_RUL_COL]
        X = df[feature_cols]
        groups = df[_BATTERY_ID_COL]
        censored = df.get(_CENSORED_COL, pd.Series(y.isna(), index=y.index))

    print(f"\nFeatures ({len(feature_cols)}): {feature_cols[:8]}{'…' if len(feature_cols) > 8 else ''}")
    print(f"Target: {args.target}  |  non-null rows: {y.notna().sum()}")

    # ── Cross-validation ─────────────────────────────────────────────────
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\nRunning {args.n_folds}-fold GroupKFold cross-validation …")

    if args.target == "soh":
        model = SoHRegressor(
            training_data_sources=["nasa_pcoe"],
            n_jobs=-1,
        )
        model._estimator = model._build_estimator()  # type: ignore[attr-defined]
        scores = model.cross_validate(X, y, groups=groups, n_splits=args.n_folds)
        _print_metrics("SoH (%)", scores)
        _honesty_check(scores, "soh")

        print(f"\nFitting final model on all {len(X)} samples …")
        model.fit(X, y)

    else:
        model = RULRegressor(
            training_data_sources=["nasa_pcoe"],
            drop_censored=True,
            n_jobs=-1,
        )
        model._estimator = model._build_estimator()  # type: ignore[attr-defined]
        scores = model.cross_validate(
            X, y, groups=groups, censored_mask=censored, n_splits=args.n_folds
        )
        _print_metrics("RUL (cycles)", scores)
        _honesty_check(scores, "rul")

        print(f"\nFitting final model on all non-censored samples …")
        model.fit(X, y, censored_mask=censored)

    # ── Save ─────────────────────────────────────────────────────────────
    out_path = args.out_dir / f"{args.target}_{timestamp}.joblib"
    model.save(out_path)
    print(f"\nModel saved → {out_path}")

    _save_importance_plot(
        model,
        feature_names=feature_cols,
        out_path=out_path.with_name(out_path.stem + "_importance.png"),
        title=f"{args.target.upper()} Feature Importances ({timestamp})",
    )


if __name__ == "__main__":
    main()
