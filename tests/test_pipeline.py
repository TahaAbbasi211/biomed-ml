import json

import numpy as np
import pytest
import yaml

from biomed import pipeline
from biomed.datasets import BaseDataset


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
