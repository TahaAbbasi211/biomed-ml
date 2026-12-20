"""Synthetic negative controls for the Part 7 review. No clinical files are required."""
from types import SimpleNamespace

import numpy as np
import pytest

from biomed.datasets.external import montage, siena_clock
from biomed.evaluation.external import score_incart
from biomed.evaluation.external_review import (
    class_errors, confidence_audit, eeg_masks, feature_diagnostics, match_clocks, summarize_eeg,
)
from scripts import report_external_pilot as report
from scripts.review_external_pilot import study_content


def test_fresh_run_can_change_timing_but_not_model_or_results():
    row = dict(git_head="abc", dirty=True, versions={}, elapsed_s=10,
               source=dict(prepare_and_fit_s=3, iterations=40), results=dict(detected=0))
    expected = study_content(dict(eeg=row, ecg=row))
    fresh = dict(row, git_head="def", dirty=False, elapsed_s=11,
                 source=dict(prepare_and_fit_s=4, iterations=40))
    assert study_content(dict(eeg=fresh, ecg=row)) == expected
    fresh["source"]["iterations"] += 1
    assert study_content(dict(eeg=fresh, ecg=row)) != expected
    assert study_content(dict(eeg=row, ecg=dict(row, results=dict(detected=1)))) != expected
    assert row["source"]["prepare_and_fit_s"] == 3


def test_reject_swapped_people_missing_arrays_and_duplicates():
    pairs = {"A": "patient1", "B": "patient2"}
    rows = {s: {"record": k} for k, s in pairs.items()}
    keys = [k + f for k in pairs for f in ("_proba", "_available_at")]
    report.check_membership(pairs, rows, keys, True)
    with pytest.raises(ValueError, match="assignment"):
        report.check_membership(pairs, dict(zip(rows, reversed(rows.values()))), keys, True)
    for invalid in (keys[:-1], keys + keys[:1], keys + ["private"]):
        with pytest.raises(ValueError, match="archive"):
            report.check_membership(pairs, rows, invalid, True)


@pytest.mark.parametrize("a,c", [
    ([89], [155]), ([90], [154]), ([90], [156]), ([160], [160]),
    ([90, 160], [155, 175]), ([647998], [648000]), ([90.], [155]),
])
def test_incart_impossible_clocks(a, c):
    with pytest.raises(ValueError, match="clock"):
        report.check_clocks(np.array(a), np.array(c))


def test_reject_different_bootstrap_and_injected_payload():
    original = {"metrics": {"S_recall": {"patient": .25}}}
    report.check_metrics({**original, "shift": {}}, original)
    for invalid in ({"metrics": {"S_recall": {"patient": 1.}}}, dict(original, private="x")):
        with pytest.raises(ValueError, match="Summary"):
            report.check_metrics(invalid, original)


def test_archive_rechecks_labels_against_source_annotations(monkeypatch, tmp_path):
    anchors = np.array([100, 300])
    labels = np.array([1, 3])
    p = np.eye(4)[labels]
    frames = [SimpleNamespace(anchor=int(t)) for t in anchors]
    _, table, detection = score_incart(frames, p, anchors, labels)
    row = dict(record="R", detector=detection, pipeline=table, pre_start=[], excluded={})
    arrays = dict(R_anchor=anchors, R_available_at=anchors+60, R_label=labels, R_proba=p)
    monkeypatch.setattr(report, "incart_references", lambda path: (anchors, labels[::-1], {}, []))
    with pytest.raises(ValueError, match="alignment"):
        report.validate_ecg({}, {"p": row}, arrays, tmp_path)


def test_duplicate_channel_numbers_rejected():
    with pytest.raises(ValueError, match="Duplicate channel"):
        montage([], "Channel 5: O1\nChannel 5: 1")


def test_siena_rejects_misleading_rate():
    with pytest.raises(ValueError, match="frequency"):
        siena_clock("PN00-4", "PN00\nData Sampling Rate: 512 Hzz", "00.00.00", 60)


def test_clock_rounding_changes_border_match_only():
    native = np.array([1, 257])
    anchors = np.array([55, 414])
    # At t=1 the rounded and continuous clocks both include 55.
    assert match_clocks(anchors, native, rounded=True).tolist() == [0, 1]
    assert match_clocks(anchors, native, rounded=False).tolist() == [0, 1]
    late = np.array([57])
    # 2*360/257 = 2.80. Rounding to 3 admits anchor 57, beyond the exact 54-sample tolerance.
    assert match_clocks(late, np.array([2]), rounded=True).tolist() == [0]
    assert match_clocks(late, np.array([2]), rounded=False).tolist() == [-1]
    with pytest.raises(ValueError):
        match_clocks(anchors[::-1], native, rounded=False)
    with pytest.raises(ValueError):
        match_clocks(anchors + .5, native, rounded=True)
    assert match_clocks(np.array([1], dtype="uint32"), native, rounded=False).tolist() == [0]


def test_full_frame_differs_from_half_open_event_and_background():
    masks = list(eeg_masks(8, [(1024, 3072), (4096, 5070)]))
    ends, full, nearby, _ = masks[0]
    assert np.flatnonzero(ends).tolist() == [0, 1]
    assert np.flatnonzero(full).tolist() == [1, 2]
    assert np.flatnonzero(nearby).tolist() == [0, 3, 5, 6, 7]
    assert not masks[1][1].any()


def test_gates_and_persistence_do_not_join_recordings():
    p = np.array([.8, .2, .8])
    x = np.zeros((3, 52))
    evidence, complete = summarize_eeg([(p, x, [(0, 3072)])] * 2)
    assert evidence["raw_gate"] == evidence["adaptive_gate"] == 2
    assert evidence["consecutive_inside"] == evidence["detected"] == 0
    assert complete.shape == (6, 52)
    with pytest.raises(ValueError, match="Misaligned"):
        summarize_eeg([(p, x[:-1], [(0, 3072)])])


def test_shift_bounds_use_source_only():
    a, b = np.ones((5, 52)), np.zeros((2, 52))
    lo = feature_diagnostics(a, b)
    hi = feature_diagnostics(a, b + 100)
    for key in lo:
        assert lo[key]["source_bounds"] == hi[key]["source_bounds"] == [1, 1]
        assert lo[key]["below"] == hi[key]["above"] == 2
    with pytest.raises(ValueError):
        feature_diagnostics(a, b[:0])


def test_s_f_error_accounting_and_whole_patient_deletions():
    a, b, c = np.zeros((3, 5, 5), int)
    a[1, 1] = 2
    b[1, 0] = b[1, 4] = b[4, 1] = 1
    labels = np.array([1, 1, 1, -1, -2])
    prob = np.eye(4)[[1, 1, 0, 1, 1]]
    offsets = np.array([20., -30., 10., np.nan, 0])
    result = class_errors({"a": a, "b": b, "c": c}, prob, labels, offsets, 1, draws=500)
    assert result["matched"] == 3 and result["missed"] == 1
    assert result["false_call_probability"]["n"] == 1
    assert result["eligible"] == 2 and result["zero_hits"] == 1
    assert result["conditional_recall"] == pytest.approx(2/3)
    assert result["delete_recall_range"] == [0., 1.]
    assert result["absolute_offset_ms"]["median"] == 20
    assert 0 < result["absent_draws"] < 500
    with pytest.raises(ValueError, match="evidence"):
        class_errors({"a": a, "b": b}, prob, labels, offsets, 3, draws=100)


def test_high_confidence_denominator_excludes_unknown_and_extra():
    data = {"r_label": np.array([3, -2, -1, 0, 1]),
            "r_proba": np.array([[.01, 0, 0, .99]]*4 + [[.03, .97, 0, 0]])}
    out = confidence_audit(data, ["r"])
    assert out["F"]["calls_ge_99"] == 2 and out["F"]["incorrect_ge_99"] == 1
    assert out["S"]["calls"] == 1 and out["S"]["calls_ge_99"] == 0
    with pytest.raises(ValueError):
        confidence_audit(data, ["r", "r"])
