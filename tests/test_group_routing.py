import json

import numpy as np
import pytest

from biomed import pipeline
from biomed.data import SignalBatch
from biomed.datasets.mitbih import MITBIHDataset, subject_ids_for
from biomed.evaluation.oof import out_of_fold_proba, out_of_fold_proba_multiclass
from biomed.models import GroupAwareCalibratedClassifier, TorchCNN1DClassifier
from biomed.features import (ECGBeatFeatures, ECGRhythmFeatures, ECGBeatRichFeatures,
                             ECGBeatDualRichFeatures, SignalWaveformFeatures)
from tests.test_mitbih_protocols import cohort, evaluation


@pytest.mark.parametrize("extractor", [
    ECGBeatFeatures(), ECGRhythmFeatures(), ECGBeatRichFeatures(),
    ECGBeatDualRichFeatures(),
    SignalWaveformFeatures(center="median", include_group_residual=True),
])
def test_record_statistics_and_temporal_context_are_isolated(extractor):
    rng = np.random.default_rng(42)
    records = np.repeat(["201", "202", "100"], 18)
    signals = rng.normal(size=(len(records), 2, 200))
    intervals = rng.uniform(.6, 1., size=(len(records), 2))
    keep = records != "202"
    intervals[~keep] *= 2

    def transform(X, g):
        result = extractor.transform(X, g)
        return result.signals if isinstance(result, SignalBatch) else result

    X = SignalBatch(signals, intervals)
    baseline = transform(X, records)
    # Negative control detects accidental pooling of templates or R-R context.
    pooled = transform(X, subject_ids_for(records))
    assert not np.allclose(baseline[keep], pooled[keep])
    np.testing.assert_array_equal(baseline[keep], transform(X[keep], records[keep]))
    X.aux[~keep] *= 3
    X.signals[~keep] *= -4
    np.testing.assert_array_equal(baseline[keep], transform(X, records)[keep])


@pytest.mark.parametrize("kind", ["cv", "nested_cv", "binary_oof", "multi_oof", "holdout"])
def test_split_feature_and_model_group_routing(kind):
    X, y, m = cohort()
    fits = []

    def ids(x):
        return x[:, 0].astype(int) // 2

    class Features:
        def fit_transform(self, x, target, groups):
            np.testing.assert_array_equal(groups, m.record_ids[ids(x)])
            self.seen = set(m.subject_ids[ids(x)])
            return x

        def transform(self, x, groups):
            np.testing.assert_array_equal(groups, m.record_ids[ids(x)])
            assert self.seen.isdisjoint(m.subject_ids[ids(x)])
            return x

    class Model:
        accepts_groups = True

        def fit(self, x, target, groups):
            np.testing.assert_array_equal(groups, m.subject_ids[ids(x)])
            fits.append(len(x))
            self.classes_ = np.unique(target)
            return self

        def predict(self, x):
            return ids(x) % len(self.classes_)

        def predict_proba(self, x):
            return np.eye(len(self.classes_))[self.predict(x)]

    if kind.endswith("oof"):
        binary = kind == "binary_oof"
        predict = out_of_fold_proba if binary else out_of_fold_proba_multiclass
        p = predict(Model, X, y % 2 if binary else y, groups=m.subject_ids,
                    n_splits=3, feature_factory=Features, feature_groups=m.record_ids)
        np.testing.assert_array_equal(p if binary else p.argmax(axis=1), y % 2 if binary else y)
    else:
        ev = evaluation() if kind == "holdout" else {"type": kind, "outer_splits": 3,
                                                      "inner_splits": 2, "param_grid": {"k": [1]}}
        cfg = {"task": "multiclass", "cv": {"n_splits": 3}, "evaluation": ev}
        pipeline.run_evaluation(cfg, Model, X, y, m.record_ids, MITBIHDataset(),
                                feature_factory=Features, model_builder=lambda params: Model(),
                                metadata=m)
    assert len(fits) == {"nested_cv": 9, "holdout": 1}.get(kind, 3)


def test_nested_bootstrap_uses_subjects(monkeypatch, tmp_path):
    X, y, m = cohort()
    monkeypatch.setattr(MITBIHDataset, "load_with_metadata", lambda self: (X, y, m))

    def bootstrap(*args, groups, **kwargs):
        np.testing.assert_array_equal(groups, m.subject_ids)
        return {"clusters": len(set(groups))}

    monkeypatch.setattr(pipeline, "bootstrap_metric_ci", bootstrap)
    cfg = {"experiment": "nested", "output_dir": tmp_path, "dataset": {"name": "mitbih"},
           "task": "multiclass", "features": [{"name": "raw"}], "model": {"name": "logreg"},
           "evaluation": {"type": "nested_cv", "outer_splits": 3, "inner_splits": 2,
                          "param_grid": {"C": [0.1]}, "n_boot": 5}}
    pipeline.run_experiment(cfg)
    report = json.loads((tmp_path / "nested" / "summary.json").read_text())
    assert report["bootstrap_ci"] == {"clusters": 43}


@pytest.mark.parametrize("filename,receiver", [
    ("ecg_cnn_strict.yaml", TorchCNN1DClassifier),
    ("ecg_cnn_calibrated_strict.yaml", GroupAwareCalibratedClassifier),
])
def test_actual_group_aware_fit_interfaces(monkeypatch, filename, receiver):
    from pathlib import Path

    X, y, m = cohort()
    cfg = pipeline.load_config(Path(__file__).resolve().parents[1] / "configs" / filename)

    class ReachedFit(Exception):
        pass

    def inspect_fit(self, x, target, groups):
        np.testing.assert_array_equal(groups, m.subject_ids[x[:, 0].astype(int) // 2])
        assert len(set(groups)) == 22 and len(x) == 88
        raise ReachedFit

    monkeypatch.setattr(receiver, "fit", inspect_fit)
    with pytest.raises(ReachedFit):
        pipeline.run_evaluation(cfg, pipeline.make_model_factory(cfg), X, y,
                                m.record_ids, MITBIHDataset(), metadata=m)
