"""Independent notification replay and error-analysis controls on synthetic scores."""
import itertools
import json

import numpy as np
import pytest

from biomed.evaluation import chbmit_event_review as audit
from biomed.evaluation.seizure_events import WIDTH, score_record, summarize


def test_sequential_replay_matches_every_short_binary_score_sequence():
    for length in range(1, 10):
        events = [(WIDTH // 2, length * WIDTH)]
        for scores in itertools.product((.49, .5), repeat=length):
            assert audit.replay(scores, events, .5, 2) == score_record(scores, .5, events)


@pytest.mark.parametrize("required,expected", [(1, [1, 5]), (2, [2]), (3, [3])])
def test_timing_variants_use_window_ends_without_cutoff_alert(required, expected):
    result = audit.replay([1, 1, 1, 0, 1, 1], [], .5, required)
    assert [a["onset"] // WIDTH for a in result["alarms"]] == expected
    assert result["alarms"][0]["clear"] == 4 * WIDTH


def test_flags_only_use_two_preceding_windows_and_opportunity_denominator():
    p = np.array([1, 1, 0, 1, 1, 0, 0])
    flags = np.zeros((len(p), 18), dtype="u1")
    flags[0, 1] = 3
    flags[1, 0] = 1
    flags[5, 1] = 8
    flags[6, 1] = 16
    row = audit.diagnose(p, flags, .5, score_record(p, .5, []))
    assert row["opportunities"] == dict(flagged=3, clear=2, false_flagged=1, false_clear=1)
    assert [a["flags"] for a in row["false_alarms"]] == [["flat", "rail"], []]
    assert not any(a["near_event"] for a in row["false_alarms"])


def test_miss_categories_and_background_boundaries():
    p = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0])
    events = [(1, WIDTH), (2 * WIDTH + 1, 4 * WIDTH),
              (5 * WIDTH, 7 * WIDTH), (7 * WIDTH, 8 * WIDTH)]
    result = score_record(p, .5, events)
    row = audit.diagnose(p, np.zeros((len(p), 18), dtype="u1"), .5, result)
    assert [m["reason"] for m in row["misses"]] == [
        "no_eligible_end", "warning_active_at_onset", "high_without_new_trigger",
        "below_threshold"]
    assert row["false_alarms"][0]["near_event"]
    assert row["misses"][1]["prior_warning_lead_s"] == 1 / audit.FS
    assert row["misses"][2]["high_ends"] == 1
    assert row["opportunities"] == dict(flagged=0, clear=3, false_clear=1)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    index = {}
    folds = []
    subjects = ["a", "b", "c"]
    p = np.array([.95, .95, .1, .2])
    for s in subjects:
        key = s + ".edf"
        train = sorted(set(subjects) - {s})
        events = [(WIDTH, 3 * WIDTH)]
        index[key] = dict(record=key, subject=s, file_samples=4 * WIDTH, events=events)
        np.savez(tmp_path / (key + ".oof.npz"), score=p, subject=s, record=key,
                 start_sample=np.arange(4) * WIDTH)
        candidates = [dict(threshold=t, sensitivity=.5, false_per_h=0) for t in audit.GRID]
        inner = [dict(test=i, train=list(set(train) - {i})) for i in train]
        choice = dict(inner=inner, threshold=.99, budget_met=True, candidates=candidates)
        policies = {}
        for name, threshold in (("fixed", .5), ("nested", .99)):
            timeline = score_record(p, threshold, events)
            policies[name] = dict(threshold=threshold, records={key: timeline},
                                  summary=summarize([timeline]))
        folds.append(dict(train=train, test=s, selection=choice, policies=policies))
    summary = {"protocol": "chbmit-offline-events-v1", "coverage": {"quality_sha256": "qc"}}
    for name in ("fixed", "nested"):
        summary[name] = {"pooled": summarize(
            r for f in folds for r in f["policies"][name]["records"].values())}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "folds.json").write_text(json.dumps(folds))
    monkeypatch.setattr(audit, "load_index", lambda *args: index)
    monkeypatch.setattr(audit, "checked_flags",
                        lambda *args: (np.zeros((4, 18), dtype="u1"), None, None))
    return tmp_path


def test_review_separates_aggregate_from_local_details(archive):
    result, local = audit.review(archive, archive, {}, "qc", audit.archive_digest(archive))
    assert result["fixed"]["timing"]["2"]["detected"] == 3
    assert result["nested"]["misses"] == {"below_threshold": 3}
    assert result["fixed"]["patient_mean_excess_per_1000"] is None
    assert len(local["nested"]) == 3
    assert ".edf" not in json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("change", ["digest", "identity", "time", "score", "overlap",
                                    "decision", "alarm", "missing", "extra"])
def test_mismatched_review_input_rejected(archive, change):
    path = archive / "a.edf.oof.npz"
    digest = audit.archive_digest(archive)
    with np.load(path) as raw:
        args = dict(raw)
    folds = json.loads((archive / "folds.json").read_bytes())
    if change == "identity":
        args["subject"] = "b"
    elif change == "time":
        args["start_sample"][0] += 1
    elif change == "score":
        args["score"][0] = np.nan
    elif change == "overlap":
        folds[0]["selection"]["inner"][0]["train"].append("a")
    elif change == "decision":
        folds[0]["selection"]["threshold"] = .5
    elif change == "alarm":
        folds[0]["policies"]["fixed"]["records"]["a.edf"]["alarms"][0]["clear"] -= 1
    elif change == "missing":
        folds.pop()
    elif change == "extra":
        np.savez(archive / "extra.oof.npz", **args)
    else:
        args["score"][-1] += .01  # no decision change
    np.savez(path, **args)
    (archive / "folds.json").write_text(json.dumps(folds))
    if change != "digest":
        digest = audit.archive_digest(archive)
    with pytest.raises(ValueError):
        audit.review(archive, archive, {}, "qc", digest)
