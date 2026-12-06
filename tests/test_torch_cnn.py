import joblib
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from biomed import pipeline
from biomed.data import SignalBatch
from biomed.datasets import BaseDataset
from biomed.models import TorchCNN1DClassifier, WeightedDecisionClassifier


def _make_wave_data(n_groups=16, per_group=4, n_classes=2, channels=1,
                    length=64, seed=0):
    rng = np.random.default_rng(seed)
    y_g = np.arange(n_groups) % n_classes
    y = np.repeat(y_g, per_group)
    groups = np.repeat([f"g{i}" for i in range(n_groups)], per_group)
    t = np.linspace(0, 4 * np.pi, length)[None, None, :]
    freqs = (1.0 + y[:, None, None] * 1.5)
    sig = np.sin(t * freqs) * (1.0 + 0.5 * y[:, None, None])
    sig = np.repeat(sig, channels, axis=1) + rng.normal(0, 0.25, size=(len(y), channels, length))
    return sig.astype(np.float32), y, groups


def test_torch_cnn_2d_binary_and_joblib_roundtrip(tmp_path):
    sig, y, _ = _make_wave_data(n_groups=12, per_group=4, n_classes=2, channels=1, length=64)
    X_2d = sig[:, 0, :]
    clf = TorchCNN1DClassifier(
        epochs=6, batch_size=16, lr=5e-3, val_fraction=0.2, patience=3, seed=0
    ).fit(X_2d, y)
    proba = clf.predict_proba(X_2d)
    pred = clf.predict(X_2d)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert set(pred) <= {0, 1}
    assert (pred == y).mean() > 0.7

    path = tmp_path / "cnn.joblib"
    joblib.dump(clf, path)
    loaded = joblib.load(path)
    assert np.allclose(loaded.predict_proba(X_2d), proba)


def test_torch_cnn_3d_multiclass_nonzero_labels_and_weighted():
    sig, y_zero, groups = _make_wave_data(
        n_groups=18, per_group=4, n_classes=3, channels=2, length=64, seed=1
    )
    y = y_zero + 1  # labels [1, 2, 3]
    clf = TorchCNN1DClassifier(
        epochs=5, batch_size=16, lr=5e-3, val_fraction=0.2, seed=1
    ).fit(sig, y, groups=groups)
    assert clf.classes_.tolist() == [1, 2, 3]
    proba = clf.predict_proba(sig)
    assert proba.shape == (len(y), 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert set(clf.predict(sig)) <= {1, 2, 3}

    # WeightedDecisionClassifier with 0-based labels
    wrapped = WeightedDecisionClassifier(
        TorchCNN1DClassifier(epochs=4, batch_size=16, val_fraction=0.0, seed=2),
        weights=[1.0, 1.0, 0.0],
    )
    assert wrapped.accepts_groups is True
    wrapped.fit(sig, y_zero, groups=groups)
    assert 2 not in set(wrapped.predict(sig))


def test_torch_cnn_hybrid_signal_batch_and_group_safe_val():
    sig, y, groups = _make_wave_data(
        n_groups=20, per_group=4, n_classes=3, channels=2, length=64, seed=3
    )
    rng = np.random.default_rng(3)
    aux = rng.normal(size=(len(y), 6)).astype(np.float32) + y[:, None] * 1.5
    batch = SignalBatch(sig, aux=aux)

    clf = TorchCNN1DClassifier(
        epochs=6, batch_size=16, lr=5e-3, val_fraction=0.2, patience=3, seed=3
    ).fit(batch, y, groups=groups)
    assert clf.train_groups_ is not None and clf.val_groups_ is not None
    assert len(clf.val_groups_) > 0
    assert set(clf.train_groups_).isdisjoint(set(clf.val_groups_))
    proba = clf.predict_proba(batch)
    assert proba.shape == (len(y), 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (clf.predict(batch) == y).mean() > 0.7


def test_cnn1d_pipeline_end_to_end(tmp_path, monkeypatch):
    sig, y, groups = _make_wave_data(
        n_groups=16, per_group=4, n_classes=2, channels=1, length=64, seed=4
    )

    class WaveDataset(BaseDataset):
        name = "wave_test"

        def load(self):
            return sig[:, 0, :], y, groups

    monkeypatch.setitem(pipeline.DATASETS, "wave_test", WaveDataset)
    cfg = {
        "experiment": "test_cnn1d_run",
        "dataset": {"name": "wave_test", "positive_labels": [1]},
        "features": [{"name": "signal_waveform", "params": {"normalize": "fold"}}],
        "model": {
            "name": "cnn1d",
            "params": {"epochs": 4, "batch_size": 16, "val_fraction": 0.2, "patience": 2},
        },
        "cv": {"n_splits": 3, "seed": 0, "grouped": True},
        "output_dir": str(tmp_path),
    }
    folds, summary = pipeline.run_experiment(cfg, save=False)
    assert len(folds) == 3
    assert summary["roc_auc"] > 0.7
