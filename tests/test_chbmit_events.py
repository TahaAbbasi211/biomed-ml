"""Independence and alignment tests with synthetic complete monitoring grids."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from biomed.evaluation import chbmit_events as cv


@pytest.fixture
def cohort():
    result = []
    for i, subject in enumerate("abcd"):
        for j in range(2):
            labels = np.array([0, -1, 1, 1, 0, 0] if j else [0] * 6)
            features = np.column_stack((np.full(6, i), labels, np.arange(6)))
            events = ((2 * cv.WIDTH, 4 * cv.WIDTH),) if j else ()
            result.append(cv.Recording(subject, f"{subject}-{j}", features, labels, events))
    return result


def test_nested_fits_only_eligible_training_rows_and_predicts_every_window(cohort, monkeypatch):
    fits = []
    original = cv.fit_model

    def trace(model, x, y, groups):
        assert np.array_equal(x[:, 1], y)
        assert np.array_equal(np.array(list("abcd"))[x[:, 0]], groups)
        assert np.all(y >= 0)
        assert len(y) == 11 * len(set(groups))
        fitted = original(model, x, y, groups)
        np.testing.assert_allclose(fitted[0].mean_, x.mean(axis=0))
        fits.append(set(groups))
        return fitted

    monkeypatch.setattr(cv, "fit_model", trace)
    report, folds, scores = cv.evaluate_pilot(cohort, draws=15)
    assert len(fits) == 16
    for fold in folds:
        train = set("abcd") - {fold["test"]}
        assert set(fold["train"]) == train
        assert {f["test"] for f in fold["selection"]["inner"]} == train
        for inner in fold["selection"]["inner"]:
            assert fits.pop(0) == set(inner["train"]) == train - {inner["test"]}
        assert fits.pop(0) == train
    assert {f["test"] for f in folds} == set("abcd")
    assert set(scores) == {r.record for r in cohort}
    assert all(len(s) == 6 for s in scores.values())
    for name in ("fixed", "nested"):
        assert report[name]["pooled"]["hours"] == 48 * 4 / 3600
        assert report[name]["pooled"]["events"] == 4
        assert report[name]["event_free_files"]["records"] == 4
    json.dumps([report, folds], allow_nan=False)


def test_outer_labels_and_events_do_not_select_threshold_or_change_scores(cohort):
    fold, scores = cv.outer_fold(cohort, "a")
    changed = [replace(r, labels=np.zeros(6), events=()) if r.subject == "a" else r
               for r in cohort]
    other, new = cv.outer_fold(changed, "a")
    assert fold["selection"] == other["selection"]
    for key in scores:
        np.testing.assert_array_equal(scores[key], new[key])
    assert other["policies"]["nested"]["summary"]["events"] == 0
    shifted = [replace(r, features=r.features + 100) if r.subject == "a" else r for r in cohort]
    assert cv.outer_fold(shifted, "a")[0]["selection"] == fold["selection"]


@pytest.mark.parametrize("rates,expected", [
    ([.2, 1, 1.01], .7), ([1.2, 1.3, 5], .5), ([.3, .3, .3], .85),
])
def test_threshold_budget_ties_and_infeasible_cases(rates, expected):
    rows = [{"threshold": t, "false_per_h": rate, "sensitivity": sens}
            for t, rate, sens in zip(cv.GRID, rates, [.3, .9, .9])]
    assert cv.choose_threshold(rows)["threshold"] == expected


def test_bad_identity_or_missing_class_fails(cohort):
    with pytest.raises(ValueError, match="unique"):
        cv.evaluate_pilot(cohort + [cohort[0]])
    with pytest.raises(ValueError, match="independent"):
        cv._predict(cohort, cohort[:1])
    with pytest.raises(ValueError, match="both classes"):
        cv._predict(cohort[2::2], cohort[:1])
    with pytest.raises(ValueError, match="without inner validation events"):
        cv.outer_fold([replace(r, events=()) for r in cohort], "b")


def test_incomplete_or_invalid_features_fail(cohort):
    with pytest.raises(ValueError, match="alignment"):
        replace(cohort[0], labels=np.zeros(5))
    with pytest.raises(ValueError, match="alignment"):
        replace(cohort[0], features=np.full((6, 3), np.nan))


@pytest.mark.parametrize("alter", ["none", "summary", "clock", "reset", "tail", "shard", "grid"])
def test_part2_handoff_requires_verified_complete_grids(tmp_path, monkeypatch, alter):
    features = tmp_path / "features"
    features.mkdir()
    (tmp_path / "plan.json").write_text("{}")
    names = cv.MultiChannelEEGFeatures().feature_names
    summary = json.dumps(dict(features=names, parameters={"negative_sampling": False},
                              channel_order=[], protocol="fixture")).encode()
    (features / "summary.json").write_bytes(summary)
    digest = hashlib.sha256(summary).hexdigest()
    (tmp_path / "quality.json").write_text(json.dumps(dict(
        source_summary_sha256="bad" if alter == "summary" else digest,
        channels=[], protocol="fixture")))
    key = "a/a.edf"
    path = features / "a.edf.npz"
    np.savez(path, record=key, subject="a", features=np.zeros((1, len(names))),
             labels=[0], start_sample_256hz=[int(alter == "grid")])
    row = dict(record=key, subject="a", case_offset_samples=int(alter == "clock"),
               file_samples=cv.WIDTH + 1, tail_samples=1, windows=1, events=[],
               gap_before_samples=None, reset_at_start=alter != "reset", flagged_windows=1,
               annotation="declared_zero", ictal_samples_in_tail=int(alter == "tail"),
               feature_sha256="bad" if alter == "shard" else hashlib.sha256(path.read_bytes()).hexdigest())
    # Cohort pinning and QC bytes are tested separately in test_chbmit_artifacts.
    monkeypatch.setattr(cv, "load_index", lambda *args: {key: row})
    monkeypatch.setattr(cv, "checked_flags", lambda *args: (None, np.array([0]), None))
    if alter == "none":
        records, coverage = cv.load_pilot(tmp_path, tmp_path, "digest")
        assert records[0].features.shape == (1, len(names))
        assert coverage["windows"] == coverage["flagged_windows"] == 1
        assert coverage["unscored_tail_s"] == 1 / cv.FS
    else:
        with pytest.raises(ValueError, match="coverage|digest|alignment|checksum"):
            cv.load_pilot(tmp_path, tmp_path, "digest")
