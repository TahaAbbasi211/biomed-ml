"""Independent review regressions using only synthetic observations."""
import json

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from biomed.data import SampleMetadata
from biomed.evaluation._split import json_metadata
from biomed.evaluation.calibration_cv import nested_calibration_cv, select_weights
from biomed.evaluation.nested_cv import nested_cross_validate
from biomed.models.calibrated import (CalibrationMap, GroupAwareCalibratedClassifier,
                                      expected_calibration_error as ece)
from biomed.models.weighted import WeightedDecisionClassifier, weighted_decision_indices
from scripts.select_ecg_weights import score_weight_grid


@pytest.mark.parametrize("labels", [[0, 2], [1, 3], [2, 0], ["ventricular", "normal"]])
def test_ece_by_identity(labels):
    eye = np.eye(2)
    for column in (None, 0, 1):
        assert ece(labels, eye, labels=labels, class_index=column) == 0
        assert ece(labels[::-1], eye, labels=labels, class_index=column) == 1


def test_ece_class_index_is_a_column_and_default_order_is_unchanged():
    p = [[.2, .5, .3], [.1, .2, .7]]
    y = ["N", "V"]
    # Column one is S, which is absent in the targets.
    assert ece(y, p, labels=["N", "S", "V"], class_index=1) == pytest.approx(.35)
    assert ece([0, 2], p) == pytest.approx(.4)
    assert ece([0, 1], [[.75, .25], [.25, .75]], n_bins=np.int64(5)) == .25


@pytest.mark.parametrize("bins", [0, -1, 1.5, True, np.bool_(False), "10", None])
def test_ece_invalid_bins(bins):
    with pytest.raises(ValueError, match="n_bins"):
        ece([1], [[0, 1]], n_bins=bins)


@pytest.mark.parametrize("y,p,labels", [
    ([], np.empty((0, 2)), [0, 1]), (0, [[1]], [0]), ([[0]], [[1]], [0]),
    ([0], [1], [0]), ([0], np.eye(2), [0, 1]), ([0], [[1]], [0, 1]),
    ([0, 2], np.eye(2), None), ([3], [[1, 0]], [0, 2]),
    ([0], [[1, 0]], [0, 0]), (["S"], [[1, 0]], ["S", None]),
    ([0], [[.2, .3]], [0, 1]),
])
def test_ece_rejects_invalid_vocabulary_or_shape(y, p, labels):
    with pytest.raises(ValueError):
        ece(y, p, labels=labels)


@pytest.mark.parametrize("column", [-1, 2, 1.5, False])
def test_ece_invalid_column(column):
    with pytest.raises(ValueError, match="class_index"):
        ece([0, 2], np.eye(2), labels=[0, 2], class_index=column)


TRAIN = np.array([[.55, .34, .11, 0], [.11, .55, .34, 0], [.34, .11, .55, 0]])


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_isotonic_zero_mass_and_valid_rows_together():
    cal = CalibrationMap("isotonic").fit(TRAIN, [0, 1, 2])
    raw = np.array([[1/3, 1/3, 1/3, 0], [.1, .2, .3, .4],
                    [0, 0, 0, 1], TRAIN[0], TRAIN[1]])
    original = raw.copy()
    p = cal.transform(raw)
    np.testing.assert_allclose(p, [[1/3, 1/3, 1/3, 0], [1/6, 2/6, 3/6, 0],
                                   [1/3, 1/3, 1/3, 0], [1, 0, 0, 0], [0, 1, 0, 0]])
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert np.isfinite(p).all()


@pytest.mark.parametrize("method", ["isotonic", "temperature", "sigmoid"])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_calibration_keeps_absent_middle_column_zero(method):
    cal = CalibrationMap(method).fit(TRAIN[:, [0, 3, 1, 2]], [0, 2, 3])
    p = cal.transform([[0, 1, 0, 0], [.3, .1, .3, .3]])
    assert np.isfinite(p).all() and not p[:, 1].any()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    for bad in ([0]*4, [1, -1, 1, 0], [np.nan, 0, 0, 1]):
        with pytest.raises(ValueError):
            cal.transform([bad])


def test_isotonic_no_mask_still_uses_original_probabilities():
    cal = CalibrationMap("isotonic").fit(TRAIN[:, :3], [0, 1, 2])
    raw = [[.33, .335, .335]]
    np.testing.assert_allclose(cal.transform(raw), raw)


def test_weighted_inference_rejects_only_suppressed_support():
    model = WeightedDecisionClassifier(DummyClassifier(), [1, 1, 1, 0]).fit([[0], [1]], [3, 3])
    np.testing.assert_array_equal(model.predict_proba([[0]]), [[0, 0, 0, 1]])
    np.testing.assert_array_equal(model.decision_scores([[0]]), np.zeros((1, 4)))
    with pytest.raises(ValueError, match="No positive eligible"):
        model.predict([[0]])


def test_weighted_decision_rejects_entire_batch():
    with pytest.raises(ValueError, match="1 of 2"):
        weighted_decision_indices([[1, 0], [0, 1]], [1, 0])
    with pytest.raises(ValueError, match="positive eligible"):
        weighted_decision_indices([[.6, .4]], [0, 0])


@pytest.mark.parametrize("weights,expected", [([1, 2, 0], 7), ([1, 1, 0], 9), ([0, 1, 0], 7)])
def test_positive_ties_and_nonconsecutive_classes(weights, expected):
    labels = np.array([9, 7, 3])
    m = WeightedDecisionClassifier(DummyClassifier(), weights, labels).fit([[0], [1]], [7, 9])
    p = m.predict_proba([[0]])
    np.testing.assert_array_equal(p, [[.5, .5, 0]])
    assert m.predict([[0]])[0] == expected
    np.testing.assert_array_equal(m.predict([[0]]), labels[weighted_decision_indices(p, weights)])


def test_grid_excludes_candidates_without_dropping_rows():
    y = np.arange(4)
    p = np.eye(4)
    suppressed, supported = [1, 1, 1, 0], [1, 1, 1, 1]
    best, score, trace = score_weight_grid(y, p, [suppressed, supported])
    assert best == supported and score == 1
    assert trace[0]["excluded"] and "1 of 4" in trace[0]["reason"]
    assert trace[1]["f1_3"] == 1
    with pytest.raises(ValueError, match="No candidate"):
        score_weight_grid(y, p, [suppressed])
    with pytest.raises(ValueError, match="Unsupported ECG grid"):
        select_weights(y, p, 0)
    with pytest.raises(ValueError, match="sum"):
        score_weight_grid(y, p * .5, [supported])


def grouped_data():
    rows = np.arange(96)
    y = rows % 4
    g = (rows // 8).astype(str)
    meta = SampleMetadata(g, g, rows.astype(str), rows)
    return np.random.default_rng(42).normal(size=(len(y), 4)) + np.eye(4)[y], y, meta


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_grouped_isotonic_with_f_in_only_one_subject():
    X, y, meta = grouped_data()
    y[(y == 3) & (meta.subject_ids != "0")] = 0
    report, a = nested_calibration_cv(
        DummyClassifier, X, y, meta, outer_splits=3, inner_splits=2,
        methods=("isotonic",), f_weights=())
    p = a["proba_isotonic"]
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert np.isfinite(p).all() and not p[meta.subject_ids == "0", 3].any()
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("factory,kind", [
    (LogisticRegression, list),
    (lambda: HistGradientBoostingClassifier(max_iter=2, early_stopping=False), int),
    (lambda: RandomForestClassifier(n_estimators=3, random_state=42), type(None)),
    (lambda: make_pipeline(StandardScaler(), LogisticRegression()), type(None)),
    (lambda: GroupAwareCalibratedClassifier(LogisticRegression(), "sigmoid", n_splits=2),
     type(None)),
])
def test_strict_json_for_both_grouped_reports(factory, kind):
    X, y, meta = grouped_data()
    report, arrays = nested_calibration_cv(
        factory, X, y, meta, outer_splits=3, inner_splits=2, methods=("raw",), f_weights=())
    folds = nested_cross_validate(lambda params: factory(), X, y, {"probe": [np.int64(1)]},
                                  groups=meta.subject_ids, task="multiclass",
                                  outer_splits=3, inner_splits=2)
    restored = json.loads(json.dumps(report, allow_nan=False))
    trace = json.loads(json.dumps(folds.attrs, allow_nan=False))["selection_audit"]
    for row, selection in zip(restored["folds"], trace):
        count = row["n_iter"]
        assert isinstance(count, kind) and count == selection["refit_iterations"]
        if kind is list:
            assert len(count) == 1 and isinstance(count[0], int) and count[0] > 0
        if kind is int:
            assert count == 2
        assert selection["selected"] == {"probe": 1}
    assert isinstance(arrays["outer_fold"], np.ndarray)


def test_structured_metadata_preserves_numeric_types_and_rejects_nan_on_write():
    data = {"steps": (np.array([[2, 3], [4, 5]]), np.float32(.5), np.bool_(True), None),
            "counter": np.int64(7)}
    result = json.loads(json.dumps(json_metadata(data), allow_nan=False))
    assert result == {"steps": [[[2, 3], [4, 5]], .5, True, None], "counter": 7}
    for x in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            json.dumps(json_metadata({"bad": np.array([x])}), allow_nan=False)
