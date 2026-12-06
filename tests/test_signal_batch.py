import numpy as np
import pytest

from biomed import pipeline
from biomed.data import SignalBatch
from biomed.datasets import BaseDataset, MITBIHDataset
from biomed.evaluation import (cross_validate, holdout_evaluate,
                               out_of_fold_proba, out_of_fold_proba_multiclass)
from biomed.features import (CombinedFeatures, ECGBeatFeatures,
                             SignalWaveformFeatures, StatsFeatures)
from biomed.models import WeightedDecisionClassifier


def test_signal_batch_construction_indexing_and_with_aux():
    sig_2d = np.arange(12.0).reshape(3, 4)
    batch = SignalBatch(sig_2d, aux=[1.0, 2.0, 3.0], signal_names=["MLII"], aux_names=["rr"])
    assert batch.shape == (3, 1, 4)
    assert batch.n_channels == 1
    assert batch.signal_len == 4
    assert batch.n_aux == 1
    assert batch.total_features == 5
    assert len(batch) == 3

    sub = batch[[0, 2]]
    assert isinstance(sub, SignalBatch)
    assert sub.shape == (2, 1, 4)
    assert sub.aux.tolist() == [[1.0], [3.0]]

    single = batch[1]
    assert single.shape == (1, 1, 4)
    assert single.aux.tolist() == [[2.0]]

    merged = batch.with_aux(np.ones((3, 2)), extra_names=["a", "b"])
    assert merged.n_aux == 3
    assert merged.aux_names == ["rr", "a", "b"]

    with pytest.raises(ValueError):
        SignalBatch(np.zeros((2, 2, 2, 2)))
    with pytest.raises(ValueError):
        SignalBatch(sig_2d, aux=np.ones((2, 1)))


def test_signal_waveform_features_modes_and_fold_normalization():
    rng = np.random.default_rng(0)
    raw = rng.normal(loc=10.0, scale=2.0, size=(12, 202))
    raw[:, 200:] = 999.0  # trailing R-R should be dropped when signal_len=200
    groups = np.repeat(["recA", "recB", "recC"], 4)

    fe_sample = SignalWaveformFeatures(
        signal_len=200, center="median", include_group_residual=True, normalize="sample"
    )
    assert fe_sample.is_stateful is False
    out_sample = fe_sample.transform(raw, groups)
    assert isinstance(out_sample, SignalBatch)
    assert out_sample.shape == (12, 2, 200)
    assert np.allclose(out_sample.signals.mean(axis=-1), 0.0, atol=1e-5)

    fe_fold = SignalWaveformFeatures(
        signal_len=200, center="median", include_group_residual=True, normalize="fold"
    )
    assert fe_fold.is_stateful is True
    with pytest.raises(RuntimeError):
        fe_fold.transform(raw[:4], groups[:4])
    tr_batch = fe_fold.fit_transform(raw[:8], groups=groups[:8])
    te_batch = fe_fold.transform(raw[8:], groups=groups[8:])
    assert tr_batch.shape == (8, 2, 200)
    assert te_batch.shape == (4, 2, 200)
    assert np.allclose(tr_batch.signals.mean(axis=(0, 2)), 0.0, atol=1e-5)


def test_combined_features_merges_signal_batch_and_2d_aux():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 178))
    combined = CombinedFeatures([
        SignalWaveformFeatures(normalize="sample"),
        StatsFeatures(),
    ])
    out = combined.fit_transform(X)
    assert isinstance(out, SignalBatch)
    assert out.shape == (10, 1, 178)
    assert out.aux.shape == (10, 10)
    assert len(out.aux_names) == 10
    assert out.aux_names[0] == "mean"


def test_ecg_beat_features_accepts_signal_batch_and_guards_zero_rr(tmp_path):
    wfdb = pytest.importorskip("wfdb")
    from tests.test_mitbih import PAIRS, write_record

    root = tmp_path / "mitdb"
    write_record(root, "100", PAIRS)
    ds_arr = MITBIHDataset(root=root, use_cache=False)
    ds_batch = MITBIHDataset(root=root, use_cache=False, as_batch=True)

    X_arr, y_arr, g_arr = ds_arr.load()
    X_batch, y_batch, g_batch = ds_batch.load()
    assert isinstance(X_batch, SignalBatch)
    assert X_batch.shape == (len(X_arr), 1, 200)
    assert X_batch.aux.shape == (len(X_arr), 2)
    assert np.array_equal(y_arr, y_batch)
    assert np.array_equal(g_arr, g_batch)

    fe = ECGBeatFeatures()
    assert np.allclose(fe.transform(X_arr, g_arr), fe.transform(X_batch, g_batch))

    zero_rr = X_arr.copy()
    zero_rr[:, 200:] = 0.0
    assert np.isfinite(fe.transform(zero_rr, g_arr)).all()
    assert wfdb is not None


class GroupSpyBatchClassifier:
    accepts_groups = True

    def __init__(self):
        self.seen_train_groups = None
        self.classes_ = None

    def fit(self, X, y, groups=None):
        assert isinstance(X, SignalBatch)
        assert groups is not None
        self.seen_train_groups = set(map(str, groups))
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        assert isinstance(X, SignalBatch)
        n = len(X)
        k = len(self.classes_)
        p = np.full((n, k), 1.0 / k)
        return p

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def test_evaluation_and_pipeline_support_signal_batch_and_accepts_groups(monkeypatch):
    rng = np.random.default_rng(42)
    n_groups, per = 12, 4
    y = np.repeat(np.array([0, 1] * (n_groups // 2)), per)
    groups = np.repeat([f"rec_{i}" for i in range(n_groups)], per)
    batch = SignalBatch(rng.normal(size=(len(y), 2, 32)), aux=rng.normal(size=(len(y), 3)))

    res_cv = cross_validate(GroupSpyBatchClassifier, batch, y, groups, n_splits=3)
    assert len(res_cv) == 3

    res_ho = holdout_evaluate(GroupSpyBatchClassifier, batch, y, groups, test_size=0.25)
    assert len(res_ho) == 1

    oof_p = out_of_fold_proba(GroupSpyBatchClassifier, batch, y, groups, n_splits=3)
    assert oof_p.shape == (len(y),)

    oof_mc = out_of_fold_proba_multiclass(
        GroupSpyBatchClassifier, batch, y, groups, n_splits=3, labels=[0, 1]
    )
    assert oof_mc.shape == (len(y), 2)

    wrapped = WeightedDecisionClassifier(GroupSpyBatchClassifier(), [1.0, 1.0])
    assert wrapped.accepts_groups is True

    class FakeBatchDataset(BaseDataset):
        name = "fake_batch"

        def load(self):
            return rng.normal(size=(len(y), 32)), y, groups

    from biomed import train
    from biomed.models import sklearn_models

    monkeypatch.setitem(pipeline.DATASETS, "fake_batch", FakeBatchDataset)
    monkeypatch.setitem(sklearn_models.MODELS, "spy_batch", lambda **kw: GroupSpyBatchClassifier())

    cfg = {
        "experiment": "test_sig_batch",
        "dataset": {"name": "fake_batch", "positive_labels": [1]},
        "features": [
            {"name": "signal_waveform", "params": {"normalize": "fold"}},
            {"name": "stats"},
        ],
        "model": {"name": "spy_batch"},
        "cv": {"n_splits": 3, "seed": 0, "grouped": True},
    }
    folds, summary = pipeline.run_experiment(cfg, save=False)
    assert len(folds) == 3
    assert "accuracy" in summary

    bundle = train.train_final_model(cfg)
    assert bundle["segment_len"] == 32
