"""Golden patient timelines use integer source samples, independent of EDF access."""
import json

import numpy as np
import pytest

from biomed.evaluation.seizure_events import (
    FS, WIDTH, paired_patient_differences, patient_statistics, score_record, summarize,
    warnings_from_scores,
)


def test_alarm_clock_reset_clear_and_truncation():
    assert warnings_from_scores([.5, .5, .5, 0, 1, 1, 1], .5) == [
        (2 * WIDTH, 4 * WIDTH), (6 * WIDTH, 7 * WIDTH)]
    assert warnings_from_scores([1, 1], .5) == []  # issue time outside coverage
    assert warnings_from_scores([1, 0, 1, 0], .5) == []


def test_new_record_resets_state_and_excludes_gap():
    left = score_record([0, 1], .5, [])
    right = score_record([1, 0], .5, [(0, WIDTH)])
    result = summarize([left, right])
    assert result["alarms"] == 0 and result["missed"] == 1
    assert result["hours"] == 16 / 3600
    assert result["mean_latency_s"] is None


def test_half_open_onsets_duplicates_misses_and_latency():
    # Issue times 8, 20, 32, 44 and 56 seconds, four seconds each.
    record = score_record([1, 1, 0] * 5, .5, [
        (8 * FS, 21 * FS), (22 * FS, 32 * FS), (43 * FS + 1, 56 * FS)])
    assert [a["kind"] for a in record["alarms"]] == [
        "detection", "duplicate", "false", "detection", "false"]
    assert [a["event_index"] for a in record["alarms"]] == [0, 0, None, 2, None]
    assert [e["latency_s"] for e in record["events"]] == [0, None, 255 / 256]
    result = summarize([record])
    assert result["sensitivity"] == 2 / 3
    assert result["alarms"] == 5 and result["duplicates"] == 1
    assert result["false_per_h"] == 120 and result["false_per_24h"] == 2880
    assert result["warning_s"] == 20 and result["time_in_warning"] == pytest.approx(1 / 3)
    assert result["median_latency_s"] == 255 / 512


def test_active_warning_before_onset_cannot_detect_later_seizures():
    r = score_record([1] * 9, .5, [(9 * FS, 15 * FS), (16 * FS, 36 * FS)])
    assert summarize([r])["missed"] == 2
    assert summarize([r])["false"] == 1
    assert summarize([r])["warning_s"] == 28


def test_adjacent_events_cannot_share_detection():
    r = score_record([1, 1, 0], .5, [(0, 2 * WIDTH), (2 * WIDTH, 3 * WIDTH)])
    assert [e["latency_s"] for e in r["events"]] == [None, 0]


@pytest.mark.parametrize("events", [
    [(-1, 3)], [(1, 1)], [(5, 7), (6, 9)], [(1, WIDTH + 1)], [(1.2, 4)], [(True, 2)],
])
def test_bad_event_or_partial_tail_rejected(events):
    with pytest.raises(ValueError, match="within scored"):
        score_record([.3], .5, events)


@pytest.mark.parametrize("scores", [[], [[0, 1]], [np.nan], [np.inf], [-.1], [1.01]])
def test_bad_scores_rejected(scores):
    with pytest.raises(ValueError, match="finite"):
        warnings_from_scores(scores, .5)


def test_patient_bootstrap_preserves_whole_patients_and_multiplicity():
    hit = score_record([1, 1, 0], .5, [(0, 3 * WIDTH)])
    miss = score_record([0] * 6, .5, [(0, WIDTH), (WIDTH, 3 * WIDTH)])
    false = score_record([1, 1, 0], .5, [])
    clusters = {"a": [hit, false], "b": [miss]}
    result = patient_statistics(clusters, 100, 8)
    assert result == patient_statistics({"b": [miss], "a": [hit, false]}, 100, 8)
    assert result["pooled"]["sensitivity"] == 1 / 3
    assert result["patient_mean"]["sensitivity"] == .5
    assert result["event_free_files"]["false"] == 1
    assert result["eligible_subjects"]["median_latency_s"] == 1
    boot = result["patient_bootstrap"]["pooled"]
    draws = np.random.default_rng(8).integers(2, size=(100, 2))
    n_a = (draws == 0).sum(axis=1)
    assert boot["median_latency_s"]["valid"] == int((n_a > 0).sum())
    assert boot["sensitivity"]["percentile_95"] == [0, 1]
    assert boot["false_per_h"]["percentile_95"] == pytest.approx([0, 150])


def test_no_events_no_detections_is_undefined_not_zero():
    r = score_record([0, 1, 0], .5, [])
    result = patient_statistics({"a": [r], "b": [r]}, 10)
    assert result["pooled"]["false_per_h"] == 0
    for name in ("sensitivity", "mean_latency_s", "median_latency_s"):
        assert result["patient_mean"][name] is None
        assert result["patient_bootstrap"]["pooled"][name] == {"valid": 0, "percentile_95": None}
    json.dumps(result, allow_nan=False)


def test_paired_contrast_resamples_same_subject_under_both_policies():
    def row(rate):
        return {"sensitivity": None, "false_per_h": rate, "time_in_warning": 0}

    pairs = [(row(43), row(41)), (row(3), row(1))]
    result = paired_patient_differences(pairs, 100, 42)
    assert result["false_per_h"]["percentile_95"] == [-2, -2]
    assert result["sensitivity"]["mean_change"] is None
    assert result["sensitivity"]["valid"] == 0
    assert "median_latency_s" not in result
    json.dumps(result, allow_nan=False)
