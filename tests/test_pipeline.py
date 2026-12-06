import json

import numpy as np
import pytest
import yaml

from biomed import pipeline, train
from biomed.datasets import BaseDataset
from biomed.evaluation import (cross_validate, holdout_evaluate,
                               out_of_fold_proba, out_of_fold_proba_multiclass)
from biomed.features import BaseFeatureExtractor
from biomed.models import MODELS, build_model


class FakeDataset(BaseDataset):
    name = "fake"

    def load(self):
        rng = np.random.default_rng(0)
        n_groups, per = 40, 4
        labels = np.repeat(np.array([1, 2] * (n_groups // 2)), per)
        groups = np.repeat([f"r{i}" for i in range(n_groups)], per)
        scale = np.where(labels == 1, 5.0, 1.0)[:, None]
        X = rng.normal(size=(len(labels), 178)) * scale
        return X, labels, groups


def test_run_experiment_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.DATASETS, "fake", FakeDataset)
    cfg = {
        "experiment": "test_run",
        "dataset": {"name": "fake", "positive_labels": [1]},
        "features": [{"name": "stats"}],
        "model": {"name": "logreg"},
        "cv": {"n_splits": 4, "seed": 0, "grouped": True},
        "output_dir": str(tmp_path),
    }
    folds, summary = pipeline.run_experiment(cfg)
    assert len(folds) == 4
    assert summary["roc_auc"] > 0.9
    assert "roc_auc_std" in summary
    assert "f1_std" in summary
    summary_path = tmp_path / "test_run" / "summary.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "repeats" not in payload
    assert payload["summary"]["f1_std"] == summary["f1_std"]


def test_run_experiment_repeats_and_std(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.DATASETS, "fake", FakeDataset)
    cfg = {
        "experiment": "test_repeats",
        "dataset": {"name": "fake", "positive_labels": [1]},
        "features": [{"name": "stats"}],
        "model": {"name": "logreg"},
        "cv": {"n_splits": 4, "seed": 0, "grouped": True, "repeats": 3},
        "output_dir": str(tmp_path),
    }
    folds, summary = pipeline.run_experiment(cfg)
    assert len(folds) == 12
    assert "repeat" in folds.columns
    assert summary["f1_std"] == pytest.approx(round(float(folds["f1"].std()), 4))
    assert summary["roc_auc_std"] == pytest.approx(
        round(float(folds["roc_auc"].std()), 4)
    )
    payload = json.loads(
        (tmp_path / "test_repeats" / "summary.json").read_text(encoding="utf-8")
    )
    assert payload["repeats"] == 3
    assert payload["summary"]["f1_std"] == summary["f1_std"]


def test_holdout_omits_std_from_summary(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.DATASETS, "fake", FakeDataset)
    cfg = {
        "experiment": "test_holdout",
        "dataset": {"name": "fake", "positive_labels": [1]},
        "features": [{"name": "stats"}],
        "model": {"name": "logreg"},
        "evaluation": {"type": "holdout", "test_size": 0.25, "seed": 0},
        "output_dir": str(tmp_path),
    }
    folds, summary = pipeline.run_experiment(cfg)
    assert len(folds) == 1
    assert not any(k.endswith("_std") for k in summary)
    text = (tmp_path / "test_holdout" / "summary.json").read_text(encoding="utf-8")
    assert "NaN" not in text


def test_pipeline_main_prints_mean_plus_minus_std(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(pipeline.DATASETS, "fake", FakeDataset)
    cfg = {
        "experiment": "test_cli",
        "dataset": {"name": "fake", "positive_labels": [1]},
        "features": [{"name": "stats"}],
        "model": {"name": "logreg"},
        "cv": {"n_splits": 4, "seed": 0, "grouped": True},
        "output_dir": str(tmp_path / "out"),
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    rc = pipeline.main([str(cfg_path)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "±" in captured.out
    assert "f1:" in captured.out


def test_build_model_supports_params_and_zero_arg_defaults():
    default_hgb = MODELS["hist_gb"]()
    assert default_hgb.random_state == 42

    custom_hgb = build_model("hist_gb", {"class_weight": "balanced", "max_iter": 20})
    assert custom_hgb.class_weight == "balanced"
    assert custom_hgb.max_iter == 20

    custom_lr = build_model("logreg", {"C": 0.25})
    assert custom_lr.named_steps["logisticregression"].C == 0.25

    with pytest.raises(KeyError):
        build_model("unknown_model")


def test_run_experiment_forwards_model_params_and_standard_scaler(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.DATASETS, "fake", FakeDataset)
    cfg = {
        "experiment": "test_params_scaler",
        "dataset": {"name": "fake", "positive_labels": [1]},
        "features": [{"name": "stats"}],
        "preprocess": "standard_scaler",
        "model": {
            "name": "hist_gb",
            "params": {"class_weight": "balanced", "max_iter": 15},
        },
        "cv": {"n_splits": 4, "seed": 0, "grouped": True},
        "output_dir": str(tmp_path),
    }
    folds, summary = pipeline.run_experiment(cfg)
    assert len(folds) == 4
    assert summary["roc_auc"] > 0.9
    payload = json.loads(
        (tmp_path / "test_params_scaler" / "summary.json").read_text(encoding="utf-8")
    )
    assert payload["dataset"] == "fake"
    assert payload["preprocess"] == "standard_scaler"
    assert payload["model_params"] == {"class_weight": "balanced", "max_iter": 15}


class StatefulSpyExtractor(BaseFeatureExtractor):
    """Test extractor that verifies fit() only sees training-fold groups."""

    is_stateful = True

    def __init__(self, log=None):
        self.mean_ = None
        self.train_groups_ = None
        self.log = log

    @property
    def feature_names(self):
        return ["centered_col0", "centered_col1"]

    def fit(self, X, y=None, groups=None):
        X_arr = np.asarray(X, dtype=float)
        self.mean_ = X_arr[:, :2].mean(axis=0)
        self.train_groups_ = None if groups is None else set(map(str, groups))
        if self.log is not None:
            self.log.append(("fit", self.train_groups_))
        return self

    def transform(self, X, groups=None):
        assert self.mean_ is not None, "transform() called before fit()"
        X_arr = np.asarray(X, dtype=float)
        if groups is not None and self.train_groups_ is not None and len(X_arr):
            te_groups = set(map(str, groups))
            if te_groups != self.train_groups_:
                assert self.train_groups_.isdisjoint(te_groups), "group leakage in stateful features!"
            if self.log is not None:
                self.log.append(("transform", te_groups))
        return X_arr[:, :2] - self.mean_


def test_stateful_features_are_fitted_inside_every_eval_split():
    rng = np.random.default_rng(7)
    n_groups, per = 24, 4
    y = np.repeat(np.array([0, 1] * (n_groups // 2)), per)
    groups = np.repeat([f"g{i}" for i in range(n_groups)], per)
    X = rng.normal(size=(len(y), 4)) + y[:, None] * 3.0

    cv_log = []
    res_cv = cross_validate(
        lambda: build_model("logreg"),
        X, y, groups, n_splits=4, seed=0, grouped=True,
        feature_factory=lambda: StatefulSpyExtractor(cv_log),
    )
    assert len(res_cv) == 4
    assert sum(1 for kind, _ in cv_log if kind == "fit") == 4

    holdout_log = []
    res_ho = holdout_evaluate(
        lambda: build_model("logreg"),
        X, y, groups, test_size=0.25, seed=0,
        feature_factory=lambda: StatefulSpyExtractor(holdout_log),
    )
    assert len(res_ho) == 1
    assert sum(1 for kind, _ in holdout_log if kind == "fit") == 1

    oof_bin = out_of_fold_proba(
        lambda: build_model("logreg"),
        X, y, groups, n_splits=4, seed=0,
        feature_factory=lambda: StatefulSpyExtractor(),
    )
    assert oof_bin.shape == y.shape

    y_multi = np.repeat(np.array([0, 1, 2] * (n_groups // 3)), per)
    X_multi = rng.normal(size=(len(y_multi), 4)) + y_multi[:, None] * 3.0
    oof_mc = out_of_fold_proba_multiclass(
        lambda: build_model("logreg"),
        X_multi, y_multi, groups, n_splits=4, seed=0, labels=[0, 1, 2],
        feature_factory=lambda: StatefulSpyExtractor(),
    )
    assert oof_mc.shape == (len(y_multi), 3)
    assert np.allclose(oof_mc.sum(axis=1), 1.0)


def test_pipeline_and_train_handle_combined_stateful_features(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.DATASETS, "fake", FakeDataset)
    monkeypatch.setitem(pipeline.FEATURES, "spy", StatefulSpyExtractor)

    cfg = {
        "experiment": "test_stateful_pipeline",
        "dataset": {"name": "fake", "positive_labels": [1]},
        "features": [{"name": "stats"}, {"name": "spy"}],
        "model": {"name": "logreg"},
        "cv": {"n_splits": 4, "seed": 0, "grouped": True},
        "output_dir": str(tmp_path),
    }
    folds, summary = pipeline.run_experiment(cfg)
    assert len(folds) == 4
    assert summary["roc_auc"] > 0.9
    payload = json.loads(
        (tmp_path / "test_stateful_pipeline" / "summary.json").read_text(encoding="utf-8")
    )
    assert payload["n_features"] == 12

    bundle = train.train_final_model(cfg)
    assert bundle["features"].is_stateful is True
    assert bundle["features"].extractors[1].mean_ is not None


def test_cnn1d_is_registered_and_raises_clear_import_error_without_torch(monkeypatch):
    import sys

    assert "cnn1d" in MODELS
    clf = build_model("cnn1d", {"epochs": 1})
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="PyTorch"):
        clf.fit(np.zeros((8, 16)), np.array([0, 1] * 4))
