"""Part 5 review controls. No patient data or network access required."""
import numpy as np
import pytest

from biomed.evaluation import ecg_generalization as ecg
from biomed.evaluation.chbmit_events import GRID, choose_threshold
from biomed.evaluation.eeg_generalization import (
    past_high_scores, sensitivity_constrained_threshold as select,
)
from biomed.evaluation.seizure_events import score_record
from scripts.review_eeg_generalization import archive_digest, review_arm


def table(sensitivity=(.8, .7, .6, .5, 0), rates=(8, 5, 3, 2, 0)):
    return [dict(threshold=t, sensitivity=s, false_per_h=r)
            for t, s, r in zip(GRID, sensitivity, rates, strict=True)]


def test_silent_setting_never_substitutes_for_infeasible_budget():
    rows = table()
    assert choose_threshold(rows)["threshold"] == .99
    result = select(rows)
    assert result["threshold"] == .95
    assert result["floor_met"] and not result["budget_met"]


def test_floor_ties_and_budget_precedence():
    assert select(table(rates=(8, 5, .99, .1, 0)))["threshold"] == .85
    assert select(table((.8, .7, .7, .7, 0), (3, .9, .8, .8, 0)))["threshold"] == .95
    result = select(table((.1, .2, .2, .1, 0), (2, 2, 1, .1, 0)))
    assert not result["floor_met"] and result["budget_met"] and result["threshold"] == .85


@pytest.mark.parametrize("s", [0, None, np.nan, np.inf, -.1, 1.01])
def test_unusable_inner_evidence_fails(s):
    with pytest.raises(ValueError):
        select(table((s,) * 5))


def test_grid_is_complete_and_not_duplicated():
    with pytest.raises(ValueError):
        select(table()[:-1])
    with pytest.raises(ValueError):
        select([table()[0]] * 5)


def test_causal_gate_boundaries_and_reset():
    p = np.r_[np.full(75, .7), .7, .71, .72, .6]
    result = past_high_scores(p)
    assert result[:75].all() and result[75:].tolist() == [False, True, True, False]
    assert past_high_scores(p[75:]).all()
    assert past_high_scores([.49, .5]).tolist() == [False, True]
    assert not past_high_scores(np.r_[np.zeros(75), .4])[-1]
    q = np.r_[p, np.ones(90)]
    np.testing.assert_array_equal(result, past_high_scores(q)[:len(p)])
    assert len(score_record(result, .5, [])["alarms"]) == 2


@pytest.mark.parametrize("bad", [[], [[0, 1]], [np.nan], [-.1], [1.01]])
def test_invalid_scores_cannot_generate_alerts(bad):
    with pytest.raises(ValueError):
        past_high_scores(bad)


def test_archived_inner_selection_does_not_depend_on_held_out_scores(monkeypatch):
    from biomed.evaluation import chbmit_events as events
    from sklearn.dummy import DummyClassifier
    import scripts.review_eeg_generalization as review

    records = [events.Recording(s, s, np.arange(6)[:, None], np.array([0, 1, 1, 0, 0, 0]),
                                ((2048, 4096),)) for s in "abcd"]
    monkeypatch.setattr(events, "_predict", lambda train, test, estimator=None:
                        {r.record: np.array([1., 1., 0., 0., 0., 0.]) for r in test})
    summary, folds, scores = events.evaluate_pilot(records, draws=5, estimator=DummyClassifier())
    patients = {r["test"]: r for r in folds}
    index = {r.record: dict(subject=r.subject, events=r.events) for r in records}
    qc = {r.record: (np.zeros((6, 18), dtype=np.uint8), r.labels) for r in records}
    monkeypatch.setattr(review, "patient_statistics", lambda c: events.patient_statistics(c, draws=5))
    _, before = review_arm(patients, scores, index, qc, summary)
    scores["a"][2] = .25
    _, after = review_arm(patients, scores, index, qc, summary)
    assert before["a"]["selection"] == after["a"]["selection"]
    scores["a"][0] = 0
    with pytest.raises(ValueError, match="event log"):
        review_arm(patients, scores, index, qc, summary)
    patients["a"]["selection"]["inner"][0]["train"].append("a")
    with pytest.raises(ValueError, match="nested"):
        review_arm(patients, scores, index, qc, summary)


def test_archive_binding_includes_filenames_and_scores(tmp_path):
    a = tmp_path / "a"
    a.write_bytes(b"first")
    digest = archive_digest(tmp_path)
    a.write_bytes(b"second")
    assert archive_digest(tmp_path) != digest
    a.write_bytes(b"first")
    (tmp_path / "b").write_bytes(b"")
    assert archive_digest(tmp_path) != digest


def test_lower_gate_builds_its_own_causal_history_and_resets():
    x = np.zeros(5400)
    x[180::360] = np.tile([1., .4, .9], 5)
    lower = ecg._detect(ecg.LowerGate, "r", x)
    full = ecg._detect(ecg.LowerGateMorphology, "r", x)
    assert len(full) > 4
    assert [(r.anchor, r.available_at) for r in lower] == [(r.anchor, r.available_at) for r in full]
    np.testing.assert_allclose([r.features for r in lower], [r.features[:7] for r in full])
    stream = ecg.LowerGateMorphology("a", fs=360, lead="MLII", unit="mV")
    stream.push("a", 0, x[None])
    stream.reset("b")
    prefix = stream.push("b", 0, x[None, :2600])
    np.testing.assert_allclose([r.features for r in prefix],
                               [r.features for r in full if r.available_at <= 2600], atol=1e-10)


def test_v_cost_changes_decisions_only_and_penalizes_extras():
    r = ecg.Candidates("a", "r", np.arange(4), np.ones((4, 48)),
                       np.array([0, 2, -1, -2]), np.array([1, 0, 2, 0]))
    p = {"r": np.array([[.9, 0, .1, 0], *[[.6, 0, .4, 0]] * 3])}
    a = ecg.outcomes([r], p)
    b = ecg.outcomes([r], p, [1, 1, 2, 1])
    assert a["calibration"] == b["calibration"]
    assert a["pipeline"]["v_recall"] == 0 and b["pipeline"]["v_recall"] == .5
    assert b["pipeline"]["per_class"]["V"]["precision"] == .5
    assert np.sum(b["pipeline"]["matrix"]) == 4
    assert b["matched"]["per_class"]["V"]["precision"] == 1
