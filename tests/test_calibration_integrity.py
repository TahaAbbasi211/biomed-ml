"""Audit the entire training ancestry of every calibration prediction."""
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from biomed import pipeline
from biomed.data import SampleMetadata, SignalBatch
from biomed.evaluation import calibration_cv as cv
from biomed.evaluation._split import fit_model
from biomed.evaluation.holdout import fit_partition
from biomed.evaluation.nested_cv import nested_cross_validate, select_histgb_iterations
from biomed.models.calibrated import CalibrationMap, GroupAwareCalibratedClassifier
from biomed.models.weighted import WeightedDecisionClassifier

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    # Two distinct recordings per subject. Column zero is a stable spy identifier.
    pos = np.arange(96)
    y = (pos % 4).astype(int)
    X = np.c_[pos, np.sin(pos) + y]
    meta = SampleMetadata((pos//16).astype(str), (pos//8).astype(str), pos.astype(str), pos)
    return X, y, meta


class FeatureSpy:
    events = []
    is_stateful = True

    def fit_transform(self, X, y, groups):
        X = X.signals[:, 0] if isinstance(X, SignalBatch) else X
        self.mean = X[:, 1].mean()
        self.events.append((X[:, 0].astype(int), groups.copy(), self.mean))
        return self.transform(X, groups)

    def transform(self, X, groups):
        X = X.signals[:, 0] if isinstance(X, SignalBatch) else X
        assert np.array_equal(groups, (X[:, 0].astype(int)//8).astype(str))
        return np.c_[X[:, 0], X[:, 1] - self.mean]


class ScaleSpy(StandardScaler):
    events = []

    def fit(self, X, y=None, **kw):
        super().fit(X, y, **kw)
        self.events.append((X[:, 0].astype(int), self.mean_.copy()))
        return self

    def transform(self, X):
        return np.c_[X[:, 0], super().transform(X)[:, 1:]]


class FitSpy(ClassifierMixin, BaseEstimator):
    accepts_groups = True
    events = []

    def fit(self, X, y, groups=None):
        assert groups is not None
        self.events.append((X[:, 0].astype(int), groups.copy(), np.mean(X[:, 1]), y.copy()))
        self.classes_, counts = np.unique(y, return_counts=True)
        self.p = counts/counts.sum()
        return self

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


@pytest.fixture(autouse=True)
def clear():
    for spy in (FitSpy, ScaleSpy, FeatureSpy):
        spy.events.clear()


@pytest.mark.parametrize("kind", ["direct", "pipeline", "weighted", "double"])
def test_routing(kind):
    X, y, meta = fixture()
    model = FitSpy()
    if kind != "direct":
        model = make_pipeline(ScaleSpy(), model)
    if kind in ("weighted", "double"):
        model = WeightedDecisionClassifier(model, [1]*4)
    if kind == "double":
        model = make_pipeline(ScaleSpy(), model)
    fit_model(model, X, y, meta.subject_ids)
    ids, groups, _, target = FitSpy.events[0]
    np.testing.assert_array_equal(ids, meta.sample_positions)
    np.testing.assert_array_equal(groups, meta.subject_ids)
    np.testing.assert_array_equal(target, y)


def test_calibrated_inner_scaler_and_group_routing():
    X, y, meta = fixture()
    g = meta.subject_ids
    base = make_pipeline(ScaleSpy(), FitSpy())
    cal = GroupAwareCalibratedClassifier(base, n_splits=3)
    fit_model(WeightedDecisionClassifier(cal, [1]*4), X, y, g)
    assert len(ScaleSpy.events) == len(FitSpy.events) == 4
    for i, ((ids, groups, _, _), (seen, means)) in enumerate(zip(FitSpy.events, ScaleSpy.events)):
        np.testing.assert_array_equal(groups, g[ids])
        np.testing.assert_array_equal(seen, ids)
        np.testing.assert_allclose(means, X[ids].mean(0))
        if i < 3:
            audit = cal.split_audit_[i]
            assert set(groups) == set(audit["train_subjects"])
            assert set(groups).isdisjoint(audit["validation_subjects"])
        else:
            assert len(ids) == len(X)


def test_factory_clones_preprocessing_inside_calibration():
    model = pipeline.make_model_factory(dict(
        preprocess="standard_scaler", model=dict(name="ecg_rf", calibration={"method": "sigmoid"},
                                                decision_weights=[1]*4)))()
    assert isinstance(model.base, GroupAwareCalibratedClassifier)
    assert isinstance(model.base.base[0], StandardScaler)


def test_unsafe_internal_compositions_fail_before_fit():
    X, y, meta = fixture()
    cal = GroupAwareCalibratedClassifier(FitSpy())
    with pytest.raises(ValueError, match="Preprocessing"):
        fit_model(make_pipeline(ScaleSpy(), cal), X, y, meta.subject_ids)
    with pytest.raises(ValueError, match="Stateful"):
        fit_partition(cal, FeatureSpy(), X, y, meta.record_ids, meta.subject_ids)
    assert not ScaleSpy.events and not FeatureSpy.events and not FitSpy.events


def test_routing_failure_is_not_retried():
    class Broken(FitSpy):
        def fit(self, X, y, groups=None):
            if groups is not None:
                raise TypeError("spy group failure")
            return self

    X, y, meta = fixture()
    with pytest.raises(TypeError, match="spy group failure"):
        fit_model(make_pipeline(ScaleSpy(), Broken()), X, y, meta.subject_ids)


def test_unknown_internal_group_route_fails():
    X, y, meta = fixture()
    model = DummyClassifier()
    model.internal_validation = True
    with pytest.raises(ValueError, match="groups route"):
        fit_model(model, X, y, meta.subject_ids)


def test_exact_reliability_boundaries():
    p = np.array([[.9, .1, 0, 0], [.05, .95, 0, 0], [0, 1, 0, 0]])
    bins, ece = cv.reliability(np.array([0, 0, 1]), p, 1)
    assert [b["bin"] for b in bins] == [1, 9]
    assert ece == pytest.approx((.1 + 2*(.975-.5))/3)


def test_global_oof_negative_control_and_corrected_ancestry(monkeypatch):
    X, y, meta = fixture()
    g = meta.subject_ids
    outer = cv.grouped_splits(y, g, 3, 42)
    calibration, weight = [], []
    original_fit, original_select = CalibrationMap.fit, cv.select_weights

    def watch_fit(self, p, labels):
        calibration.append(labels.copy())
        return original_fit(self, p, labels)

    def watch_weights(labels, p, f):
        weight.append(labels.copy())
        return original_select(labels, p, f)

    monkeypatch.setattr(CalibrationMap, "fit", watch_fit)
    monkeypatch.setattr(cv, "select_weights", watch_weights)
    # Distinct label patterns distinguish accidental swaps of equally sized subjects.
    y[::17] = 2
    report, arrays = cv.nested_calibration_cv(
        lambda: make_pipeline(ScaleSpy(), FitSpy()), SignalBatch(X), y, meta,
        feature_factory=FeatureSpy, outer_splits=3, inner_splits=2, fixed_outer=outer)
    assert len(FitSpy.events) == len(FeatureSpy.events) == len(ScaleSpy.events) == 9
    assert len(calibration) == len(weight) == 6
    np.testing.assert_array_equal(arrays["sample_ids"], meta.sample_ids)
    for i, (tr, va) in enumerate(outer):
        # A global OOF predictor contributing rows to tr was trained on va.
        ancestors = [g[a] for a, b in outer if len(np.intersect1d(tr, b))]
        with pytest.raises(ValueError, match="Outer validation"):
            cv.audit_dependencies(g[va], ancestors)
        cv.audit_dependencies(g[va], [e[1] for e in FitSpy.events[3*i:3*i+3]])
        for labels in calibration[2*i:2*i+2] + weight[2*i:2*i+2]:
            np.testing.assert_array_equal(labels, y[tr])
        np.testing.assert_array_equal(np.flatnonzero(arrays["outer_fold"] == i), va)
        np.testing.assert_array_equal(arrays[f"inner_rows_{i}"], tr)
        membership = arrays[f"inner_fold_{i}"]
        assert set(membership) == {0, 1}
        assert report["folds"][i]["inner_coverage"] == len(tr)
        for j in range(3):
            idx = 3*i+j
            ids, groups, center, target = FitSpy.events[idx]
            expected = tr if j == 2 else tr[membership != j]
            np.testing.assert_array_equal(ids, expected)
            np.testing.assert_array_equal(target, y[expected])
            np.testing.assert_array_equal(groups, g[expected])
            assert set(groups).isdisjoint(g[np.setdiff1d(np.arange(len(y)), expected)])
            seen, rec, mean = FeatureSpy.events[idx]
            np.testing.assert_array_equal(seen, expected)
            np.testing.assert_array_equal(rec, meta.record_ids[expected])
            assert mean == pytest.approx(X[expected, 1].mean(), abs=1e-6)
            np.testing.assert_array_equal(ScaleSpy.events[idx][0], expected)
            assert abs(center) < 1e-6
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("change", ["labels", "signals"])
def test_fixed_outer_perturbation(change):
    X, y, meta = fixture()
    splits = cv.grouped_splits(y, meta.subject_ids, 3, 42)
    tr, va = splits[0]

    def run():
        clear_spies = (FeatureSpy, ScaleSpy, FitSpy)
        for spy in clear_spies:
            spy.events.clear()
        report, arrays = cv.nested_calibration_cv(
            lambda: make_pipeline(ScaleSpy(), FitSpy()), X, y, meta, feature_factory=FeatureSpy,
            outer_splits=3, inner_splits=2, fixed_outer=splits)
        return report["folds"][0], arrays, [spy.events[:3] for spy in clear_spies]

    a, first, before = run()
    if change == "labels":
        y[va] = (y[va] + 1) % 4
    else:
        X[va, 1] += 500
    b, second, after = run()
    for old, new in zip(before, after):
        for e, f in zip(old, new):
            for x1, x2 in zip(e, f):
                np.testing.assert_array_equal(x1, x2)
    assert a["weights"] == b["weights"] and a["calibration"] == b["calibration"]
    np.testing.assert_array_equal(first["inner_proba_0"], second["inner_proba_0"])
    for key in ("raw", "temperature", "sigmoid"):
        np.testing.assert_array_equal(first["proba_"+key][va], second["proba_"+key][va])


def test_missing_class_in_training_and_metrics():
    X, y, meta = fixture()
    y[16:][y[16:] == 3] = 0
    report, arrays = cv.nested_calibration_cv(
        DummyClassifier, X, y, meta, outer_splits=3, inner_splits=2,
        methods=("raw", "temperature", "sigmoid", "isotonic"))
    for m in report["methods"].values():
        p = arrays["proba_" + m["probability_source"]]
        np.testing.assert_allclose(p.sum(1), 1)
        assert not p[:16, 3].any()
        assert np.isfinite(m["pooled"]["log_loss"])
    zero = np.array([0, 2])
    null = cv.probability_metrics(zero, np.eye(4)[zero], zero)
    assert null["ap_s"] is None and null["brier"] == null["ece"] == 0


def test_held_labels_do_not_change_real_fitted_probabilities():
    from sklearn.linear_model import LogisticRegression

    X, y, meta = fixture()
    splits = cv.grouped_splits(y, meta.subject_ids, 3, 42)
    _, va = splits[0]

    def run():
        return cv.nested_calibration_cv(
            lambda: make_pipeline(StandardScaler(), LogisticRegression()), X, y, meta,
            outer_splits=3, inner_splits=2, fixed_outer=splits)

    before, a = run()
    y[va[::3]] = 2
    after, b = run()
    assert np.ptp(a["proba_raw"][va, 0]) > .1
    for key in ["calibration", "weights"]:
        assert before["folds"][0][key] == after["folds"][0][key]
    assert before["folds"][0]["metrics"] != after["folds"][0]["metrics"]
    for key in ("raw", "temperature", "sigmoid"):
        np.testing.assert_array_equal(a["proba_" + key][va], b["proba_" + key][va])
    np.testing.assert_array_equal(a["inner_proba_0"], b["inner_proba_0"])


def test_invalid_fixed_membership():
    g = np.repeat([1, 2], 2)
    with pytest.raises(ValueError, match="overlap"):
        cv.grouped_splits(g, g, 2, 42, [([0, 2], [1, 3])]*2)
    with pytest.raises(ValueError, match="exactly one"):
        cv.grouped_splits(g, g, 2, 42, [([0, 1], [2, 3])]*2)


def test_weight_tie_and_probability_separation():
    p = np.eye(4)
    y = np.arange(4)
    assert cv.select_weights(y, p, 1) == [1, min(cv.S_GRID), min(cv.V_GRID), 1]
    raw = cv.probability_metrics(y, p, y)
    suppressed = cv.probability_metrics(y, p, np.array([0, 1, 2, 0]))
    assert raw["per_class"]["F"]["f1"] == 1 and suppressed["per_class"]["F"]["f1"] == 0
    for name in ("brier", "log_loss", "ece", "ece_s", "ap_s"):
        assert raw[name] == suppressed[name]


def config(name):
    return pipeline.load_config(ROOT / "configs" / (name + ".yaml"))


@pytest.mark.parametrize("suffix", ["ds1_cv", "nested"])
def test_historical_and_safe_histgb(suffix):
    old = pipeline.make_model_factory(config("ecg_hist_gb_rich"))()
    assert old.early_stopping == "auto"
    cfg = config("research_ecg_hist_gb_" + suffix)
    assert cfg["dataset"]["params"] == {"subset": "DS1", "use_cache": False}
    assert pipeline.make_model_factory(cfg)().early_stopping is False
    if suffix == "nested":
        assert cfg["evaluation"]["param_grid"]["max_iter"] == [25, 50, 75, 100, 150]


def test_staged_selection_on_restricted_population():
    X, y, meta = fixture()
    cfg = config("research_ecg_hist_gb_nested")
    cfg["model"]["params"]["min_samples_leaf"] = 2
    builder = pipeline.make_model_builder(cfg)
    tr, va = cv.grouped_splits(y, meta.subject_ids, 3, 42)[0]

    def run():
        return select_histgb_iterations(builder, X[tr], y[tr], meta[tr], [1, 3],
                                        n_splits=2, feature_factory=FeatureSpy)

    model, _, audit = run()
    assert model.n_iter_ == audit["selected_max_iter"] and not model.do_early_stopping_
    assert set(audit["train_subjects"]).isdisjoint(meta.subject_ids[va])
    for fold in audit["folds"]:
        a = np.flatnonzero(np.isin(meta.subject_ids, fold["train_subjects"]))
        b = np.flatnonzero(np.isin(meta.subject_ids, fold["validation_subjects"]))
        assert not fold["subject_overlap_count"]
        assert set(a).union(b) == set(tr)
        fe = FeatureSpy()
        data = fe.fit_transform(X[a], y[a], meta.record_ids[a])
        pred = builder({"max_iter": 1}).fit(data, y[a]).predict(fe.transform(X[b], meta.record_ids[b]))
        assert fold["scores"][0] == pytest.approx(f1_score(
            y[b], pred, average="macro", labels=[0, 1, 2]))
    y[va] = 0
    X[va] += 999
    assert run()[2] == audit


def test_nested_histgb_audit_and_refit():
    X, y, meta = fixture()
    builder = pipeline.make_model_builder(config("research_ecg_hist_gb_nested"))
    folds = nested_cross_validate(
        builder, X, y, {"max_iter": [1, 2]}, groups=meta.subject_ids,
        feature_groups=meta.record_ids, outer_splits=3, inner_splits=2,
        task="multiclass", feature_factory=FeatureSpy)
    for fold in folds.attrs["selection_audit"]:
        assert fold["early_stopping"] is False
        assert fold["refit_iterations"] == fold["selected"]["max_iter"]
        assert len(fold["candidates"]) == 2
        for inner in fold["inner"]:
            assert not inner["subject_overlap_count"]
            assert set(inner["train_subjects"] + inner["validation_subjects"]) == set(fold["train_subjects"])
