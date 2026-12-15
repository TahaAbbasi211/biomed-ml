import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from biomed import compare, pipeline
from biomed.datasets import BaseDataset
from biomed.evaluation import (
    bootstrap_metric_ci,
    compute_metrics,
    nested_cross_validate,
    paired_bootstrap_diff,
)
from biomed.features import BaseFeatureExtractor

ROOT = Path(__file__).resolve().parents[1]


class _SpyGroupFeatureExtractor(BaseFeatureExtractor):
    """Stateful extractor checking that fit() never sees held-out validation groups."""

    is_stateful = True

    def __init__(self, log=None):
        self.mean_ = None
        self.train_groups_ = None
        self.log = log

    @property
    def feature_names(self):
        return ["gid", "f1", "f2", "f3"]

    def fit(self, X, y=None, groups=None):
        arr = np.asarray(X, dtype=float)
        self.mean_ = arr[:, 1:].mean(axis=0)
        self.train_groups_ = None if groups is None else set(map(str, groups))
        if self.log is not None:
            self.log.append(("fe_fit", len(self.train_groups_ or ())))
        return self

    def transform(self, X, groups=None):
        arr = np.asarray(X, dtype=float)
        if groups is not None and self.train_groups_ is not None:
            g_set = set(map(str, groups))
            if g_set != self.train_groups_:
                assert self.train_groups_.isdisjoint(g_set), "stateful feature leakage!"
        out = arr.copy()
        out[:, 1:] = out[:, 1:] - self.mean_
        return out


class _SpyDisjointClassifier:
    """Classifier asserting train groups (embedded in col 0) stay disjoint from eval."""

    def __init__(self, C=1.0, log=None):
        self.C = C
        self.log = log
        self._lr = LogisticRegression(C=C, max_iter=500)
        self._train_groups = None
        self.classes_ = None

    def fit(self, X, y):
        arr = np.asarray(X, dtype=float)
        self._train_groups = set(arr[:, 0].astype(int).tolist())
        self._lr.fit(arr[:, 1:], y)
        self.classes_ = self._lr.classes_
        if self.log is not None:
            self.log.append((len(self._train_groups), self.C))
        return self

    def predict(self, X):
        arr = np.asarray(X, dtype=float)
        eval_groups = set(arr[:, 0].astype(int).tolist())
        assert self._train_groups.isdisjoint(eval_groups), "group leakage inside nested CV!"
        return self._lr.predict(arr[:, 1:])

    def predict_proba(self, X):
        arr = np.asarray(X, dtype=float)
        eval_groups = set(arr[:, 0].astype(int).tolist())
        assert self._train_groups.isdisjoint(eval_groups), "group leakage inside nested CV!"
        return self._lr.predict_proba(arr[:, 1:])


def test_nested_cv_no_group_leakage_and_stateful_features():
    rng = np.random.default_rng(7)
    n_groups, per = 18, 6
    y_g = np.array([0, 1] * (n_groups // 2))
    y = np.repeat(y_g, per)
    gids = np.repeat(np.arange(n_groups), per)
    groups = np.array([f"rec_{g}" for g in gids])
    X_sig = rng.normal(size=(len(y), 3)) + y[:, None] * 2.5
    X = np.column_stack([gids.astype(float), X_sig])

    fe_log, fit_log = [], []
    grid = {"C": [0.05, 1.0, 5.0]}
    folds, oof = nested_cross_validate(
        lambda cand: _SpyDisjointClassifier(C=cand["C"], log=fit_log),
        X,
        y,
        param_grid=grid,
        groups=groups,
        outer_splits=3,
        inner_splits=2,
        seed=42,
        grouped=True,
        task="binary",
        scoring="roc_auc",
        feature_factory=lambda: _SpyGroupFeatureExtractor(fe_log),
        return_oof=True,
    )
    assert len(folds) == 3
    # 3 outer * (3 candidates * 2 inner + 1 outer refit) = 21 fits total
    assert len(fit_log) == 21
    assert len(fe_log) == 21
    assert oof["pred"].shape == y.shape
    assert oof["proba"].shape == y.shape
    assert np.allclose(
        folds["selection_gap"],
        folds["inner_best_score"] - folds["roc_auc"],
    )
    for js, d in zip(folds["selected_params"], oof["selected_params"]):
        parsed = json.loads(js)
        assert parsed == d
        assert parsed["C"] in grid["C"]

    # Multiclass with macro_labels and a rare class missing from one inner fold
    g_mc = np.arange(14)
    # Only 2 rare-class-2 groups -> an inner 3-fold split can omit class 2 in train
    y_g_mc = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2])
    y_mc = np.repeat(y_g_mc, 4)
    gids_mc = np.repeat(g_mc, 4)
    groups_mc = np.array([f"pat_{g}" for g in gids_mc])
    X_mc = np.column_stack([
        gids_mc.astype(float),
        rng.normal(size=(len(y_mc), 3)) + y_mc[:, None] * 2.5,
    ])
    folds_mc, oof_mc = nested_cross_validate(
        lambda cand: _SpyDisjointClassifier(C=cand["C"]),
        X_mc,
        y_mc,
        param_grid={"C": [0.2, 2.0]},
        groups=groups_mc,
        outer_splits=3,
        inner_splits=2,
        seed=0,
        grouped=True,
        task="multiclass",
        labels=[0, 1, 2],
        macro_labels=[0, 1],
        scoring="macro_f1",
        return_oof=True,
    )
    assert len(folds_mc) == 3
    assert oof_mc["proba"].shape == (len(y_mc), 3)
    assert np.allclose(oof_mc["proba"].sum(axis=1), 1.0)


def test_bootstrap_metric_ci_matches_explicit_resampling_and_cluster_width():
    rng = np.random.default_rng(12)
    n_groups, per = 20, 8
    gids = np.repeat(np.arange(n_groups), per)
    groups = np.array([f"rec_{g}" for g in gids])
    y_g = np.array([0, 1] * (n_groups // 2))
    y = np.repeat(y_g, per)
    proba = np.clip(y * 0.75 + 0.1 + rng.normal(0.0, 0.18, size=len(y)), 0.01, 0.99)
    pred = (proba >= 0.5).astype(int)

    n_boot = 60
    res_clust = bootstrap_metric_ci(
        y, pred, proba=proba, groups=groups, n_boot=n_boot, ci=0.95, seed=42
    )

    # Brute-force reference using identical RNG sequence for cluster draws
    uniq = np.unique(groups)
    G = len(uniq)
    by_g = [np.where(groups == u)[0] for u in uniq]
    draws = np.random.default_rng(42).integers(0, G, size=(n_boot, G))
    explicit = {m: [] for m in ("accuracy", "precision", "recall", "f1", "roc_auc")}
    for b in range(n_boot):
        idx = np.concatenate([by_g[g] for g in draws[b]])
        yb, pred_b, proba_b = y[idx], pred[idx], proba[idx]
        m = compute_metrics(yb, pred_b, proba_b)
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            explicit[k].append(m[k])

    for k, vals in explicit.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        assert res_clust["metrics"][k]["ci_low"] == pytest.approx(lo, abs=1e-12)
        assert res_clust["metrics"][k]["ci_high"] == pytest.approx(hi, abs=1e-12)
        assert res_clust["metrics"][k]["se"] == pytest.approx(np.std(vals, ddof=1), abs=1e-12)

    # Row-level exact check when roc_auc is included
    res_row = bootstrap_metric_ci(
        y, pred, proba=proba, groups=None, n_boot=n_boot, ci=0.95, seed=9
    )
    rng_ref = np.random.default_rng(9)
    row_f1 = []
    row_auc = []
    for _ in range(n_boot):
        idx = rng_ref.integers(0, len(y), size=len(y))
        m = compute_metrics(y[idx], pred[idx], proba[idx])
        row_f1.append(m["f1"])
        row_auc.append(m["roc_auc"])
    assert res_row["metrics"]["f1"]["ci_low"] == pytest.approx(np.percentile(row_f1, 2.5), abs=1e-12)
    assert res_row["metrics"]["roc_auc"]["ci_high"] == pytest.approx(
        np.percentile(row_auc, 97.5), abs=1e-12
    )

    # Highly correlated clusters: clustered CI must be much wider than naive row CI
    n_cl, per_cl = 20, 25
    y_cl = np.repeat([0, 1] * (n_cl // 2), per_cl)
    pred_cl = y_cl.copy()
    # Flip 4 whole clusters completely wrong while 16 clusters are 100% right
    for bad_c in (0, 3, 10, 15):
        pred_cl[bad_c * per_cl:(bad_c + 1) * per_cl] = 1 - pred_cl[bad_c * per_cl]
    g_cl = np.repeat([f"cl_{i}" for i in range(n_cl)], per_cl)
    ci_naive = bootstrap_metric_ci(y_cl, pred_cl, groups=None, metrics=["f1"], n_boot=400, seed=42)
    ci_grp = bootstrap_metric_ci(y_cl, pred_cl, groups=g_cl, metrics=["f1"], n_boot=400, seed=42)
    w_naive = ci_naive["metrics"]["f1"]["ci_high"] - ci_naive["metrics"]["f1"]["ci_low"]
    w_grp = ci_grp["metrics"]["f1"]["ci_high"] - ci_grp["metrics"]["f1"]["ci_low"]
    assert w_grp > 2.5 * w_naive

    # Non-contiguous multiclass labels [1, 2, 3]
    y_mc = np.tile([1, 2, 3], 30)
    pred_mc = y_mc.copy()
    pred_mc[:6] = 1
    res_mc = bootstrap_metric_ci(
        y_mc, pred_mc, groups=None, task="multiclass",
        labels=[1, 2, 3], macro_labels=[1, 2], n_boot=50, seed=0,
    )
    assert {"accuracy", "macro_f1", "f1_1", "f1_2"} == set(res_mc["metrics"])

    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_metric_ci(y, pred, n_boot=5)
    with pytest.raises(ValueError, match="ci"):
        bootstrap_metric_ci(y, pred, ci=1.0)
    with pytest.raises(ValueError, match="Length mismatch"):
        bootstrap_metric_ci(y, pred[:-1])


def test_paired_bootstrap_diff_signal_vs_null_and_clustering():
    rng = np.random.default_rng(19)
    n_groups, per = 24, 6
    gids = np.repeat(np.arange(n_groups), per)
    groups = np.array([f"rec_{g}" for g in gids])
    y = np.repeat([0, 1] * (n_groups // 2), per)

    # Model A makes lots of noise; Model B is clearly stronger
    proba_a = np.clip(0.5 + (y - 0.5) * 0.25 + rng.normal(0.0, 0.25, size=len(y)), 0.01, 0.99)
    proba_b = np.clip(0.5 + (y - 0.5) * 0.85 + rng.normal(0.0, 0.10, size=len(y)), 0.01, 0.99)
    pred_a = (proba_a >= 0.5).astype(int)
    pred_b = (proba_b >= 0.5).astype(int)

    for grp in (groups, None):
        for metric in ("f1", "roc_auc"):
            sig = paired_bootstrap_diff(
                y, pred_a, pred_b, proba_a=proba_a, proba_b=proba_b,
                groups=grp, metric=metric, n_boot=300, seed=42,
            )
            assert sig["diff"] > 0.1
            assert sig["ci_low"] > 0.0
            assert sig["p_value"] < 0.05

    # Also allow proba=None when metric != 'roc_auc'
    sig_no_proba = paired_bootstrap_diff(
        y, pred_a, pred_b, groups=groups, metric="f1", n_boot=150, seed=42
    )
    assert sig_no_proba["diff"] > 0.1 and sig_no_proba["p_value"] < 0.05

    # Null check: identical predictions & probabilities
    null_res = paired_bootstrap_diff(
        y, pred_b, pred_b, proba_a=proba_b, proba_b=proba_b,
        groups=groups, metric="f1", n_boot=100, seed=42,
    )
    assert null_res["diff"] == 0.0
    assert null_res["ci_low"] == 0.0
    assert null_res["ci_high"] == 0.0
    assert null_res["p_value"] == 1.0

    # Multiclass paired diff (row multinomial path & cluster path)
    y_mc = np.repeat([0, 1, 2] * 12, 4)
    g_mc = np.repeat([f"p_{i}" for i in range(36)], 4)
    pred_mc_a = y_mc.copy()
    pred_mc_a[::3] = (pred_mc_a[::3] + 1) % 3
    pred_mc_b = y_mc.copy()
    mc_row = paired_bootstrap_diff(
        y_mc, pred_mc_a, pred_mc_b, groups=None,
        metric="macro_f1", task="multiclass", labels=[0, 1, 2], n_boot=150, seed=0,
    )
    mc_grp = paired_bootstrap_diff(
        y_mc, pred_mc_a, pred_mc_b, groups=g_mc,
        metric="macro_f1", task="multiclass", labels=[0, 1, 2], n_boot=150, seed=0,
    )
    assert mc_row["diff"] > 0.2 and mc_row["p_value"] < 0.05
    assert mc_grp["diff"] == pytest.approx(mc_row["diff"]) and mc_grp["p_value"] < 0.05


class _FakeNestedDataset(BaseDataset):
    name = "fake_nested"

    def load(self):
        rng = np.random.default_rng(3)
        n_groups, per = 24, 4
        labels = np.repeat(np.array([1, 2] * (n_groups // 2)), per)
        groups = np.repeat([f"r_{i}" for i in range(n_groups)], per)
        scale = np.where(labels == 1, 4.5, 1.0)[:, None]
        X = rng.normal(size=(len(labels), 178)) * scale
        return X, labels, groups


def test_pipeline_runs_nested_cv_with_bootstrap_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.DATASETS, "fake_nested", _FakeNestedDataset)
    out_dir = tmp_path / "out"
    cfg = {
        "experiment": "test_nested_run",
        "dataset": {"name": "fake_nested", "positive_labels": [1]},
        "features": [{"name": "stats"}],
        "model": {"name": "logreg"},
        "evaluation": {
            "type": "nested_cv",
            "outer_splits": 3,
            "inner_splits": 2,
            "seed": 42,
            "grouped": True,
            "scoring": "f1",
            "n_boot": 50,
            "param_grid": {"C": [0.1, 1.0]},
        },
        "output_dir": str(out_dir),
    }
    folds, summary = pipeline.run_experiment(cfg, save=True)
    assert len(folds) == 3
    assert "selected_params" in folds.columns
    assert "selection_gap" in summary
    assert all(isinstance(v, float) for v in summary.values())

    payload = json.loads((out_dir / "test_nested_run" / "summary.json").read_text(encoding="utf-8"))
    assert len(payload["selected_params"]) == 3
    assert payload["bootstrap_ci"]["n_boot"] == 50
    assert payload["bootstrap_ci"]["clustered"] is True
    assert payload["bootstrap_ci"]["metrics"]["f1"]["ci_low"] <= payload["bootstrap_ci"]["metrics"]["f1"]["ci_high"]

    loaded = compare.load_summaries(out_dir)
    assert [r["experiment"] for r in loaded] == ["test_nested_run"]


def test_eval_nested_bootstrap_script_and_plot_synthetic(tmp_path):
    path = ROOT / "scripts" / "eval_nested_bootstrap.py"
    spec = importlib.util.spec_from_file_location("eval_nested_bootstrap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(5)
    # Synthetic Heart array matching HeartDiseaseDataset schema
    nh = 60
    yh = np.array([0, 1] * (nh // 2))
    Xh = np.column_stack([
        rng.normal(55, 8, nh) + 5 * yh,
        rng.integers(0, 2, nh),
        rng.integers(1, 5, nh),
        rng.normal(130, 12, nh),
        rng.normal(240, 35, nh),
        rng.integers(0, 2, nh),
        rng.integers(0, 3, nh),
        rng.normal(150, 18, nh) - 18 * yh,
        rng.integers(0, 2, nh),
        np.abs(rng.normal(1, 0.8, nh)) + 1.4 * yh,
        rng.integers(1, 4, nh),
        rng.integers(0, 4, nh),
        rng.choice([3.0, 6.0, 7.0], nh),
    ])
    heart_res = mod.evaluate_heart_stage_d(
        Xh, yh, outer_splits=3, inner_splits=2, n_boot=30, seed=42
    )
    assert heart_res["status"] == "ok"
    assert set(heart_res["models"]) == {"logreg_default", "logreg_nested", "rf_default", "rf_nested"}

    # Synthetic Bonn S, F, N segments
    t = np.arange(178) / 173.61
    Xe_list, ye_list, ge_list = [], [], []
    for set_name, lbl in [("S", 1), ("F", 2), ("N", 3)]:
        for r in range(8):
            for _ in range(3):
                sig = (
                    65.0 * np.sin(2.0 * np.pi * 6.0 * t) + rng.normal(0, 4, 178)
                    if set_name == "S"
                    else 15.0 * np.sin(2.0 * np.pi * 11.0 * t) + rng.normal(0, 9, 178)
                )
                Xe_list.append(sig)
                ye_list.append(lbl)
                ge_list.append(f"{set_name}_{r}")
    eeg_res = mod.evaluate_eeg_stage_d(
        np.asarray(Xe_list), np.asarray(ye_list), np.asarray(ge_list),
        outer_splits=3, inner_splits=2, n_boot=30, seed=42,
    )
    assert eeg_res["status"] == "ok"
    assert set(eeg_res["models"]) == {"logreg_21", "rf_21", "rf_28", "rf_28_nested"}

    # Synthetic ECG summary matching evaluate_ecg_stage_d schema for plotting check
    ecg_stub = {
        "status": "ok",
        "ds1_nested_cv": {
            "cv_summary": {"macro_f1": 0.72, "inner_best_score": 0.74, "selection_gap": 0.02}
        },
        "ds2_models": {
            "ecg_rf_57_weighted": {"bootstrap_ci": {"metrics": {
                "macro_f1": {"estimate": 0.68, "ci_low": 0.61, "ci_high": 0.75},
                "f1_1": {"estimate": 0.17, "ci_low": 0.06, "ci_high": 0.34},
            }}},
            "ecg_rf_90_rich": {"bootstrap_ci": {"metrics": {
                "macro_f1": {"estimate": 0.70, "ci_low": 0.63, "ci_high": 0.78},
                "f1_1": {"estimate": 0.20, "ci_low": 0.07, "ci_high": 0.40},
            }}},
            "ecg_hist_gb_90_rich": {"bootstrap_ci": {"metrics": {
                "macro_f1": {"estimate": 0.703, "ci_low": 0.644, "ci_high": 0.796},
                "f1_1": {"estimate": 0.188, "ci_low": 0.045, "ci_high": 0.448},
            }}},
        },
        "naive_vs_clustered_hist_gb_ds2": {
            "macro_f1": {"cluster_ci_width": 0.152, "naive_ci_width": 0.013, "width_ratio": 11.7},
            "f1_1": {"cluster_ci_width": 0.403, "naive_ci_width": 0.037, "width_ratio": 11.0},
        },
    }
    out_png = tmp_path / "nested_ci.png"
    ret = mod.plot_nested_bootstrap_summary(
        {"heart": heart_res, "eeg": eeg_res, "ecg": ecg_stub}, out_png
    )
    assert ret == out_png
    assert out_png.exists() and out_png.stat().st_size > 5000


def test_stage_d_configs_are_valid_yaml():
    expected = [
        ("heart_logreg_nested.yaml", "heart_cleveland", False, 13),
        ("heart_rf_nested.yaml", "heart_cleveland", False, 13),
        ("eeg_interictal_rf_nested.yaml", "eeg_bonn", True, 28),
    ]
    for fname, ds_name, grouped, n_feats in expected:
        cfg = pipeline.load_config(ROOT / "configs" / fname)
        assert cfg["dataset"]["name"] == ds_name
        ev = cfg["evaluation"]
        assert ev["type"] == "nested_cv"
        assert ev["grouped"] is grouped
        assert ev["param_grid"]
        assert ev["n_boot"] >= 100
        ds = pipeline.build_dataset(cfg["dataset"])
        fe = pipeline.make_feature_factory(cfg, ds)()
        assert len(fe.feature_names) == n_feats
