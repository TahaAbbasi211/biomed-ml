"""Synthetic controls for the Part 4 scientific review. No patient files required."""
from copy import deepcopy
import json

import numpy as np
import pytest

from biomed.evaluation.causal_replay import beat_pairs
from biomed.evaluation.causal_review import (
    _trace, completion_time, filter_review, miss_pattern, paired_review,
)
from biomed.evaluation.chbmit_events import GRID
from biomed.evaluation.seizure_events import score_record, summarize
from biomed.streaming import ECGStream


@pytest.mark.parametrize("stage,expected", [
    (0, "no_nearby_anchor"), (1, "below_energy_gate"), (2, "refractory"),
    (3, "matching_competition"),
])
def test_miss_categories_follow_furthest_observed_stage(stage, expected):
    lists = [[200, 400] if i < stage else [400] for i in range(3)]
    assert miss_pattern(254, *lists) == expected
    assert miss_pattern(255, *lists) == "no_nearby_anchor"
    assert miss_pattern(30, *lists) == "before_eligible_anchor"


def test_separate_detector_trace_recreates_noisy_chunked_decisions():
    stream = ECGStream("fixture", fs=360, lead="MLII", unit="mV")
    x = np.random.default_rng(42).normal(0, .03, 3600)
    x[250::180] += 5
    rows = []
    for pos in range(0, x.size, 37):
        rows.extend(stream.push("fixture", pos, x[None, pos:pos + 37]))
    _, _, accepted = _trace(x, stream)
    assert len(accepted) > 5
    assert accepted == [(f.anchor, f.available_at) for f in rows]


@pytest.mark.parametrize("ref", [[-1], [1.5], [np.nan], np.array([4, 3], dtype=np.uint32)])
def test_bad_reference_positions_rejected_even_with_no_detections(ref):
    with pytest.raises(ValueError):
        beat_pairs([], ref)


def test_serial_service_carries_backlog_and_recovers():
    finish = completion_time(0., .1, .14)
    assert finish == pytest.approx(.24)
    finish = completion_time(finish, .2, .01)
    assert finish == pytest.approx(.25)
    assert completion_time(finish, .3, .01) == pytest.approx(.31)


def test_filter_delay_is_frequency_dependent_and_anti_aliasing_is_active():
    data = filter_review()
    assert data["eeg"]["stopband_peak_db"] < -80
    for stage in data.values():
        lag = dict(zip(stage["hz"], stage["group_delay_ms"]))
        assert lag[1] > lag[10] > 0
        assert 0 < stage["step_1pct_s"] < 4
    assert data["eeg"]["group_delay_ms"][3] == pytest.approx(130.38, abs=.05)
    assert data["qrs"]["group_delay_ms"][3] == pytest.approx(42.60, abs=.05)
    json.dumps(data, allow_nan=False)


def _folds(scores):
    index, folds = {}, []
    for subject, values in scores.items():
        others = sorted(set(scores) - {subject})
        key = subject + ".edf"
        events = [[0, 5 * 1024]]
        index[key] = dict(windows=5, events=events, subject=subject)
        inner = [{"test": item, "train": sorted(set(others) - {item})} for item in others]
        selection = dict(inner=inner, threshold=.99, budget_met=True,
                         candidates=[dict(threshold=t, sensitivity=.5, false_per_h=0.)
                                     for t in GRID])
        policies = {}
        for name, threshold in (("fixed", .5), ("nested", .99)):
            row = score_record(values, threshold, events)
            policies[name] = dict(records={key: row}, threshold=threshold, summary=summarize([row]))
        folds.append(dict(test=subject, train=others, selection=selection, policies=policies))
    return folds, index


HIT = [1, 1, 0, 0, 0]
LATE = [0, 1, 1, 0, 0]
MISS = [0] * 5


def test_paired_event_transitions_and_shared_hit_delay():
    a, index = _folds(dict(a=HIT, b=HIT, c=MISS, d=MISS))
    b, _ = _folds(dict(d=MISS, c=HIT, b=MISS, a=LATE))
    result = paired_review(a, b, index, "nested", draws=100)
    assert result["event_transitions"] == dict(both=1, offline_only=1, causal_only=1, neither=1)
    assert result["sensitivity"]["mean_change"] == 0
    assert result["shared_hit_delay_s"]["mean_change"] == 4
    assert result["shared_hit_delay_s"]["percentile_95"] == [4., 4.]
    assert 0 < result["shared_hit_delay_s"]["valid"] < 100
    assert result == paired_review(a, b, index, "nested", draws=100)


def test_no_shared_hits_has_no_delay_estimate():
    folds, index = _folds(dict(a=MISS, b=MISS, c=MISS))
    result = paired_review(folds, folds, index, "fixed", draws=10)
    assert result["shared_hit_delay_s"]["mean_change"] is None
    assert result["shared_hit_delay_s"]["valid"] == 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("change", ["clock", "delay", "exposure", "subject", "summary"])
def test_pairing_rejects_misaligned_inputs(change):
    original, index = _folds(dict(a=HIT, b=MISS, c=HIT))
    changed = deepcopy(original)
    arm = changed[0]["policies"]["fixed"]
    record = arm["records"]["a.edf"]
    if change == "clock":
        record["events"][0]["end"] -= 1
    elif change == "delay":
        record["events"][0]["latency_s"] = 0.
    elif change == "exposure":
        record["samples"] -= 1
    elif change == "subject":
        changed[0]["train"].append("a")
    else:
        arm["summary"]["detected"] += 1
    with pytest.raises(ValueError):
        paired_review(original, changed, index, "fixed")
