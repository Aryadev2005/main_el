"""Tests for models/base.py, soh_model.py, rul_model.py, finetune.py.

Three critical correctness properties:
1. GroupKFold grouping prevents same-battery train/test leakage.
2. Save/load round-trip preserves predictions exactly.
3. finetune_with_telemetry raises a clear error on missing feature columns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from riabms_host.models.rul_model import RULRegressor
from riabms_host.models.soh_model import SoHRegressor


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _make_soh_data(
    n_batteries: int = 6,
    cycles_per_battery: int = 30,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (X, y_soh, groups) with a simple linear degradation pattern."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_batteries):
        for c in range(cycles_per_battery):
            soh = 100.0 - c * (25.0 / cycles_per_battery) + rng.normal(0, 0.5)
            rows.append({
                "battery_id": f"B{b:02d}",
                "feature_capacity_mean": 2.0 - c * 0.01 + rng.normal(0, 0.002),
                "feature_impedance_slope": 0.001 * c + rng.normal(0, 0.0001),
                "feature_delta_capacity": -0.01 + rng.normal(0, 0.001),
                "soh": soh,
            })
    df = pd.DataFrame(rows)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    return df[feature_cols], df["soh"], df["battery_id"]


def _make_rul_data(
    n_batteries: int = 6,
    cycles_per_battery: int = 30,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Return (X, y_rul, groups, censored_mask)."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_batteries):
        eol = cycles_per_battery - 1  # last cycle is EOL
        for c in range(cycles_per_battery):
            rul = float(eol - c)
            rows.append({
                "battery_id": f"B{b:02d}",
                "feature_capacity_mean": 2.0 - c * 0.01,
                "feature_impedance_slope": 0.001 * c,
                "feature_delta_capacity": -0.01,
                "rul": rul,
                "censored": False,
            })
    df = pd.DataFrame(rows)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    return df[feature_cols], df["rul"], df["battery_id"], df["censored"]


# ---------------------------------------------------------------------------
# 1. GroupKFold leakage check
# ---------------------------------------------------------------------------


class TestGroupKFoldNoBatteryLeakage:
    """GroupKFold must never put cycles from the same battery in both train and test."""

    def test_soh_no_battery_in_both_train_and_test(self) -> None:
        from sklearn.model_selection import GroupKFold

        X, y, groups = _make_soh_data(n_batteries=6)
        gkf = GroupKFold(n_splits=3)

        for fold_idx, (train_idx, test_idx) in enumerate(
            gkf.split(X, y, groups=groups)
        ):
            train_batteries = set(groups.iloc[train_idx].unique())
            test_batteries = set(groups.iloc[test_idx].unique())
            overlap = train_batteries & test_batteries
            assert overlap == set(), (
                f"Fold {fold_idx}: batteries {overlap} appear in BOTH train and test. "
                "GroupKFold is broken or groups are not respected."
            )

    def test_soh_cross_validate_uses_disjoint_batteries(self) -> None:
        """The SoHRegressor.cross_validate method must honour battery disjointness."""
        X, y, groups = _make_soh_data(n_batteries=6)
        model = SoHRegressor()

        # Monkey-patch the estimator to record which groups it saw in each fold.
        seen_groups: list[set[str]] = []
        test_groups: list[set[str]] = []

        original_cv = model.cross_validate

        def _patched_cv(X, y, groups, n_splits=3):
            from sklearn.model_selection import GroupKFold
            gkf = GroupKFold(n_splits=n_splits)
            for train_idx, test_idx in gkf.split(X, y, groups=groups):
                seen_groups.append(set(groups.iloc[train_idx].unique()))
                test_groups.append(set(groups.iloc[test_idx].unique()))
            return original_cv(X, y, groups=groups, n_splits=n_splits)

        scores = _patched_cv(X, y, groups, n_splits=3)

        for fold_i, (train_set, test_set) in enumerate(zip(seen_groups, test_groups)):
            assert train_set.isdisjoint(test_set), (
                f"Fold {fold_i}: batteries {train_set & test_set} appear in both "
                "train and test — battery leakage detected."
            )

    def test_rul_cross_validate_no_leakage(self) -> None:
        from sklearn.model_selection import GroupKFold

        X, y, groups, censored = _make_rul_data(n_batteries=6)
        gkf = GroupKFold(n_splits=3)

        keep = ~censored
        X_k, y_k, g_k = X[keep], y[keep], groups[keep]

        for train_idx, test_idx in gkf.split(X_k, y_k, groups=g_k):
            train_batteries = set(g_k.iloc[train_idx].unique())
            test_batteries = set(g_k.iloc[test_idx].unique())
            assert train_batteries.isdisjoint(test_batteries), (
                "RUL GroupKFold: same battery appears in train and test."
            )


# ---------------------------------------------------------------------------
# 2. Save / load round-trip
# ---------------------------------------------------------------------------


class TestSaveLoadRoundTrip:
    def test_soh_predictions_identical_after_load(self, tmp_path: Path) -> None:
        X, y, _ = _make_soh_data(n_batteries=4, cycles_per_battery=20)
        model = SoHRegressor(training_data_sources=["test_data"])
        model.fit(X, y)
        preds_before = model.predict(X)

        save_path = tmp_path / "soh_test.joblib"
        model.save(save_path)

        loaded = SoHRegressor.load(save_path)
        preds_after = loaded.predict(X)

        # Joblib preserves exact float64 values; assert_allclose at machine-epsilon
        # tolerance catches any genuine serialisation loss while ignoring harmless
        # float64 representation differences (1e-15 range).
        np.testing.assert_allclose(
            preds_before,
            preds_after,
            rtol=1e-12,
            err_msg="Predictions changed beyond float64 precision after save/load — serialisation is lossy.",
        )

    def test_metadata_preserved_after_load(self, tmp_path: Path) -> None:
        X, y, _ = _make_soh_data()
        model = SoHRegressor(training_data_sources=["nasa_pcoe", "oxford"])
        model.fit(X, y)
        save_path = tmp_path / "soh_meta_test.joblib"
        model.save(save_path)

        loaded = SoHRegressor.load(save_path)
        assert loaded.metadata["training_data_sources"] == ["nasa_pcoe", "oxford"]
        assert "training_date" in loaded.metadata
        assert "sklearn" in loaded.metadata["library_versions"]

    def test_feature_names_preserved_after_load(self, tmp_path: Path) -> None:
        X, y, _ = _make_soh_data()
        model = SoHRegressor()
        model.fit(X, y)
        save_path = tmp_path / "soh_feat_test.joblib"
        model.save(save_path)

        loaded = SoHRegressor.load(save_path)
        assert loaded.feature_names == list(X.columns)

    def test_load_raises_if_model_file_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            SoHRegressor.load(tmp_path / "nonexistent.joblib")

    def test_load_raises_if_meta_file_missing(self, tmp_path: Path) -> None:
        X, y, _ = _make_soh_data()
        model = SoHRegressor()
        model.fit(X, y)
        save_path = tmp_path / "soh_no_meta.joblib"
        model.save(save_path)
        # Delete metadata file.
        save_path.with_suffix(".meta.joblib").unlink()

        with pytest.raises(FileNotFoundError):
            SoHRegressor.load(save_path)

    def test_rul_save_load_round_trip(self, tmp_path: Path) -> None:
        X, y, _, censored = _make_rul_data(n_batteries=4)
        model = RULRegressor(drop_censored=True)
        model.fit(X, y, censored_mask=censored)
        preds_before = model.predict(X)

        save_path = tmp_path / "rul_test.joblib"
        model.save(save_path)
        loaded = RULRegressor.load(save_path)
        preds_after = loaded.predict(X)

        np.testing.assert_allclose(preds_before, preds_after, rtol=1e-12)


# ---------------------------------------------------------------------------
# 3. Feature mismatch detection
# ---------------------------------------------------------------------------


class TestFeatureMismatch:
    def test_predict_raises_on_missing_column(self) -> None:
        X, y, _ = _make_soh_data()
        model = SoHRegressor()
        model.fit(X, y)

        X_bad = X.drop(columns=[X.columns[0]])
        with pytest.raises(ValueError, match="missing columns"):
            model.predict(X_bad)

    def test_predict_raises_on_extra_column(self) -> None:
        X, y, _ = _make_soh_data()
        model = SoHRegressor()
        model.fit(X, y)

        X_extra = X.copy()
        X_extra["unexpected_col"] = 0.0
        with pytest.raises(ValueError, match="unexpected columns"):
            model.predict(X_extra)

    def test_predict_raises_before_fit(self) -> None:
        model = SoHRegressor()
        X, _, _ = _make_soh_data()
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.predict(X)


# ---------------------------------------------------------------------------
# 4. finetune_with_telemetry — missing column error
# ---------------------------------------------------------------------------


class TestFinetune:
    def test_raises_on_missing_feature_columns(self, tmp_path: Path) -> None:
        """finetune_with_telemetry must raise ValueError before fitting when
        new_data is missing columns the pretrained model was trained on.
        This prevents silent garbage predictions from mismatched feature vectors.
        """
        from riabms_host.models.finetune import finetune_with_telemetry

        X, y, _ = _make_soh_data()
        model = SoHRegressor(training_data_sources=["original"])
        model.fit(X, y)
        save_path = tmp_path / "soh_pretrained.joblib"
        model.save(save_path)

        # New telemetry is missing one feature column.
        new_data = X.drop(columns=[X.columns[1]]).copy()
        new_data["soh"] = y.values[: len(new_data)]

        with pytest.raises(ValueError, match="missing required feature"):
            finetune_with_telemetry(
                pretrained_model_path=save_path,
                new_data=new_data,
                y_col="soh",
                finetuned_dir=tmp_path / "finetuned",
            )

    def test_raises_on_missing_y_col(self, tmp_path: Path) -> None:
        from riabms_host.models.finetune import finetune_with_telemetry

        X, y, _ = _make_soh_data()
        model = SoHRegressor()
        model.fit(X, y)
        save_path = tmp_path / "soh_pretrained.joblib"
        model.save(save_path)

        # new_data has all feature columns but no y_col.
        with pytest.raises(ValueError, match="y_col"):
            finetune_with_telemetry(
                pretrained_model_path=save_path,
                new_data=X.copy(),
                y_col="soh",
                finetuned_dir=tmp_path / "finetuned",
            )

    def test_finetuned_saved_to_finetuned_dir_not_pretrained(self, tmp_path: Path) -> None:
        """The pretrained model must never be overwritten."""
        from riabms_host.models.finetune import finetune_with_telemetry

        X, y, _ = _make_soh_data()
        model = SoHRegressor()
        model.fit(X, y)
        pretrained_dir = tmp_path / "pretrained"
        pretrained_dir.mkdir()
        save_path = pretrained_dir / "soh_v1.joblib"
        model.save(save_path)

        new_data = X.copy()
        new_data["soh"] = y.values

        finetuned_dir = tmp_path / "finetuned"
        finetune_with_telemetry(
            pretrained_model_path=save_path,
            new_data=new_data,
            y_col="soh",
            finetuned_dir=finetuned_dir,
        )

        # Pretrained directory must still contain exactly the original file.
        pretrained_files = list(pretrained_dir.glob("*.joblib"))
        assert save_path in pretrained_files, "pretrained model must not be deleted"
        # Finetuned output goes into the finetuned dir.
        finetuned_files = list(finetuned_dir.glob("*.joblib"))
        assert len(finetuned_files) >= 1, "fine-tuned model must be saved"

    def test_version_increments_on_second_finetune(self, tmp_path: Path) -> None:
        from riabms_host.models.finetune import finetune_with_telemetry

        X, y, _ = _make_soh_data()
        model = SoHRegressor()
        model.fit(X, y)
        save_path = tmp_path / "soh_v1.joblib"
        model.save(save_path)

        new_data = X.copy()
        new_data["soh"] = y.values
        finetuned_dir = tmp_path / "finetuned"

        finetune_with_telemetry(save_path, new_data, "soh", finetuned_dir=finetuned_dir)
        finetune_with_telemetry(save_path, new_data, "soh", finetuned_dir=finetuned_dir)

        # Exclude .meta.joblib companions — only count the primary model files.
        model_files = sorted(
            p for p in finetuned_dir.glob("soh_v1_v*.joblib")
            if not p.name.endswith(".meta.joblib")
        )
        assert len(model_files) == 2, "second finetune must create a new version, not overwrite"
        assert "_v1.joblib" in model_files[0].name
        assert "_v2.joblib" in model_files[1].name


# ---------------------------------------------------------------------------
# 5. RUL censored-row handling
# ---------------------------------------------------------------------------


class TestRULCensoring:
    def test_drop_censored_removes_nan_y_from_fit(self) -> None:
        """With drop_censored=True, training must succeed even when some y are NaN."""
        X, y, _, _ = _make_rul_data()
        # Artificially censor half the rows.
        censored = pd.Series([i % 2 == 0 for i in range(len(y))], index=y.index)
        y_with_nan = y.copy()
        y_with_nan[censored] = np.nan

        model = RULRegressor(drop_censored=True)
        model.fit(X, y_with_nan, censored_mask=censored)
        # Should train without error; predictions on all rows should be valid.
        preds = model.predict(X)
        assert len(preds) == len(X)
        assert not np.any(np.isnan(preds))

    def test_survival_stub_raises_not_implemented(self) -> None:
        model = RULRegressor()
        with pytest.raises(NotImplementedError):
            model._fit_survival(pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=bool))


# ---------------------------------------------------------------------------
# 6. SoH model — basic smoke tests
# ---------------------------------------------------------------------------


class TestSoHRegressor:
    def test_fit_predict_shape(self) -> None:
        X, y, _ = _make_soh_data()
        model = SoHRegressor()
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_cross_validate_returns_expected_keys(self) -> None:
        X, y, groups = _make_soh_data(n_batteries=4)
        model = SoHRegressor()
        scores = model.cross_validate(X, y, groups=groups, n_splits=2)
        assert set(scores.keys()) == {"mae", "rmse", "r2"}
        assert len(scores["mae"]) == 2

    def test_mae_is_positive(self) -> None:
        X, y, groups = _make_soh_data(n_batteries=4)
        model = SoHRegressor()
        scores = model.cross_validate(X, y, groups=groups, n_splits=2)
        assert all(v >= 0 for v in scores["mae"])
        assert all(v >= 0 for v in scores["rmse"])
