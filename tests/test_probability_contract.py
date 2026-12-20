"""Class identities must survive missing training classes and nested wrappers."""
import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from biomed.evaluation.nested_cv import nested_cross_validate
from biomed.evaluation.oof import out_of_fold_proba_multiclass
from biomed.evaluation.probabilities import align_predict_proba, positive_proba
from biomed.models.calibrated import GroupAwareCalibratedClassifier as Calibrated
from biomed.models.weighted import WeightedDecisionClassifier as Weighted


def weighted():
    return Weighted(DummyClassifier(strategy="prior"), [1, 2, 1, 0])


@pytest.mark.parametrize("classes", [[0, 1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2],
                                     [0, 2], [1, 3]])
def test_weighted_oof_missing_columns(classes):
    y = np.tile(classes, 12)
    X = np.arange(len(y))[:, None]
    g = np.repeat(np.arange(6), len(y)//6)
    p = out_of_fold_proba_multiclass(weighted, X, y, groups=g, n_splits=3, labels=range(4))
    m = weighted().fit(X, y)
    assert p.shape[1] == len(m.classes_) == 4
    np.testing.assert_array_equal(m.classes_, np.arange(4))
    np.testing.assert_allclose(p, np.tile(np.bincount(y, minlength=4)/len(y), (len(y), 1)))
    np.testing.assert_allclose(p.sum(1), 1)
    if classes == [0, 2]:
        # Historical assignment iterated observed labels over a padded matrix.
        old = np.zeros_like(p)
        old[:, m.base.classes_] = m.predict_proba(X)[:, :2]
        assert np.all(old[:, 2] == 0) and np.all(old.sum(1) == .5)
        assert np.all(p[:, 2] == .5)


@pytest.mark.parametrize("source,target", [([12, 4], [4, 9, 12]), (["S", "N"], ["N", "V", "S"])])
def test_permuted_vocabulary(source, target):
    np.testing.assert_allclose(align_predict_proba([[.3, .7]], source, target), [[.7, 0, .3]])
    X = np.arange(4)[:, None]
    model = Weighted(DummyClassifier(), [4, 0, 1], labels=target).fit(X, source * 2)
    np.testing.assert_allclose(model.predict_proba(X)[0], [.5, 0, .5])
    np.testing.assert_allclose(model.decision_scores(X)[0], [2, 0, .5])
    assert np.all(model.predict(X) == target[0])


@pytest.mark.parametrize("p,src,dst", [
    ([.4, .6], [0, 1], [0, 1]), ([[.5, .5]], [0], [0, 1]),
    ([[1]], [1], [2]), ([[.5, .5]], [1, 1], [1, 2]), ([[1]], [1], [1, 1]),
    ([[.4, 0]], [0, 1], [0, 1]), ([[np.nan]], [0], [0]), ([[np.inf]], [0], [0]),
    ([[-.01, 1.01]], [0, 1], [0, 1]), ([[1], [1]], [0], [0]),
    ([[1]], [None], [0]), ([[1]], [np.nan], [0]),
])
def test_invalid_probability_contract(p, src, dst):
    with pytest.raises(ValueError):
        align_predict_proba(p, src, dst, n_rows=1)


def test_positive_identity():
    class Reversed:
        classes_ = [1, 0]

        def predict_proba(self, X):
            return [[.8, .2]]

    assert positive_proba(Reversed(), [0])[0] == .8


def test_bootstrap_auc_column_identity():
    from biomed.evaluation.bootstrap import bootstrap_metric_ci, paired_bootstrap_diff

    y = np.tile([0, 1], 12)
    p = np.eye(2)[y]
    r = bootstrap_metric_ci(y, y, p[:, ::-1], n_boot=10, proba_classes=[1, 0])
    assert r["metrics"]["roc_auc"]["estimate"] == 1
    pair = paired_bootstrap_diff(y, y, y, p[:, ::-1], p, metric="roc_auc", n_boot=10,
                                 proba_a_classes=[1, 0], proba_b_classes=[0, 1])
    assert pair["estimate_a"] == pair["estimate_b"] == 1


@pytest.mark.parametrize("method", ["temperature", "sigmoid", "isotonic"])
@pytest.mark.parametrize("outside", [False, True])
def test_clone_pipeline_calibration_joblib(tmp_path, method, outside):
    X = np.arange(60)[:, None]
    y = np.tile([0, 2], 30)
    g = np.repeat(np.arange(6), 10)
    base = DummyClassifier() if outside else weighted()
    model = Calibrated(make_pipeline(StandardScaler(), base), method, ensemble=outside)
    if outside:
        model = Weighted(model, [1, 1, 3, 0])
    model = clone(model).fit(X, y, groups=g)
    p = model.predict_proba(X)
    assert p.shape == (60, len(model.classes_))
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_allclose(p[:, model.classes_ == 2], .5, atol=1e-5)
    if outside:
        assert not p[:, [1, 3]].any() and np.all(model.predict(X) == 2)
    path = tmp_path / "roundtrip.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict_proba(X), p)


def test_legacy_weighted_pickle_state():
    m = weighted().fit([[0], [1]], [0, 2])
    state = vars(m).copy()
    del state["labels"]
    state["classes_"] = np.array([0, 2])
    restored = Weighted.__new__(Weighted)
    restored.__setstate__(state)
    assert len(restored.classes_) == 4
    np.testing.assert_allclose(restored.predict_proba([[0]]), [[.5, 0, .5, 0]])


def test_nested_cv_global_vocabulary():
    y = np.tile([1, 3], 24)
    _, oof = nested_cross_validate(
        lambda params: weighted(), np.arange(len(y))[:, None], y, {},
        groups=np.repeat(np.arange(6), 8), outer_splits=3, inner_splits=2,
        task="multiclass", labels=[0, 1, 2, 3], return_oof=True)
    np.testing.assert_allclose(oof["proba"], np.tile([0, .5, 0, .5], (48, 1)))


def test_nested_cv_reordered_string_vocabulary():
    y = np.tile(["b", "c"], 24)
    _, oof = nested_cross_validate(
        lambda params: DummyClassifier(), np.arange(len(y))[:, None], y, {},
        groups=np.repeat(np.arange(6), 8), outer_splits=3, inner_splits=2,
        task="multiclass", labels=["c", "a", "b"], return_oof=True)
    np.testing.assert_allclose(oof["proba"], np.tile([.5, 0, .5], (48, 1)))
