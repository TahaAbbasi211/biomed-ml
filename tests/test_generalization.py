"""Cross-patient and stream invariants on synthetic data only."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from biomed.evaluation import chbmit_events as events
from biomed.evaluation import ecg_generalization as ecg
from biomed.evaluation import eeg_generalization as eeg
from biomed.evaluation.generalization import (
    PastMedian, association, calibration, fixed_tree, paired_change, shift,
)
from biomed.streaming import ECGStream, EEGStream
from scripts.profile_patient_signals import descriptors, profiles


def test_history_is_prior_only_and_copied():
    state = PastMedian(2)
    a = np.array([4.])
    assert state.update(a) is None
    a[0] = 100
    assert state.update([6])[0] == 4
    assert state.update([20])[0] == 5
    assert state.update([1])[0] == 13
    for bad in ([2, 3], [np.nan], []):
        with pytest.raises(ValueError):
            state.update(bad)


def test_past_contrast_uses_only_preceding_75_rows_and_resets():
    x = np.arange(100.)[:, None]
    a = eeg.past_contrast(x)
    assert a[0, 1] == eeg.past_contrast(x[50:])[0, 1] == 0
    assert a[99, 1] == 99 - np.median(x[24:99])
    x[80:] *= -1
    np.testing.assert_array_equal(eeg.past_contrast(x)[:80], a[:80])


def test_shift_excludes_zero_iqr_keeps_missing_undefined():
    x = np.column_stack((np.arange(11), np.ones(11)))
    r = shift(x, x + 5, ["a", "b"])
    assert r["distance"] == 1 and r["excluded"] == 1 and r["by_feature"] == {"a": 1.}
    assert shift(x * -2, (x + 5) * -2, ["a", "b"])["distance"] == pytest.approx(1)
    assert shift(x, x[:0], ["a", "b"])["distance"] is None
    assert shift(x[:, 1:], x[:, 1:], ["b"])["distance"] is None
    with pytest.raises(ValueError):
        shift(x, x, ["a", "a"])


def test_pairing_missing_values_and_undefined_correlations():
    old, new = {"a": 1., "b": None}, {"a": 3., "b": 4.}
    result = paired_change(old, new)
    assert result["eligible"] == 1 and result["percentile_95"] == [2., 2.]
    assert result == paired_change(old, new)
    assert paired_change({"b": None}, {"b": 1.})["mean"] is None
    assert association(old, new) == {"subjects": 1, "spearman": None}
    with pytest.raises(ValueError):
        paired_change(old, {"b": 2})


def test_probability_quality_binary_and_multiclass():
    assert calibration([1], [[.2, .8]])["brier"] == pytest.approx(.04)
    assert calibration([1], [[.2, .8, 0, 0]])["brier"] == pytest.approx(.08)
    with pytest.raises(ValueError):
        calibration([0], [[.5, .2]])


def test_detector_identity_morphology_prefix_and_reset():
    x = np.zeros((1, 3600))
    x[0, 180::360] = np.arange(1, 11)
    kwargs = dict(fs=360, lead="MLII", unit="mV")
    original = ECGStream("a", **kwargs).push("a", 0, x)
    stream = ecg.MorphologyStream("a", **kwargs)
    frames = [f for i in range(0, x.shape[1], 111)
              for f in stream.push("a", i, x[:, i:i+111])]
    assert len(frames) >= 5
    assert [(r.anchor, r.available_at) for r in frames] == [
        (r.anchor, r.available_at) for r in original]
    values = np.stack([r.features for r in frames])
    assert values.shape == (len(frames), 48)
    np.testing.assert_allclose(values[:, :7], [r.features for r in original], atol=1e-10)
    np.testing.assert_array_equal(values[0, -19:], 0)
    np.testing.assert_allclose(values[1, -19:], values[1, 10:29] - values[0, 10:29])
    stream.reset("b")
    x[:, 1800:] = 0
    prefix = stream.push("b", 0, x[:, :1800])
    assert len(prefix) == sum(r.available_at <= 1800 for r in frames)
    np.testing.assert_allclose([r.features for r in prefix], values[:len(prefix)], atol=1e-10)


def test_pipeline_penalizes_misses_and_extras_but_not_matched_q():
    y = np.array([0, 2, -1, -2])
    p = np.eye(4)[[0, 2, 2, 0]]
    r = ecg.classification_metrics(y, p, [1, 0, 3, 0], end_to_end=True)
    assert r["matrix"][2][4] == 2 and r["matrix"][4][2] == 1
    assert r["v_recall"] == pytest.approx(1 / 3)
    assert r["per_class"]["V"]["precision"] == .5
    assert r["per_class"]["N"]["predicted"] == 1
    assert r["per_class"]["F"]["recall"] is None
    m = ecg.classification_metrics(y, p, [1, 0, 3, 0], end_to_end=False)
    assert m["v_recall"] == 1 and m["macro_nsvf"] == .5
    with pytest.raises(ValueError):
        ecg.classification_metrics(y, p, [1, 0, 0, 0], end_to_end=True)
    with pytest.raises(ValueError):
        ecg.classification_metrics(y, p[:, :3], [1, 0, 3, 0], end_to_end=True)


def candidates(i, subject):
    return ecg.Candidates(subject, str(i), np.arange(4), np.full((4, 2), i),
                          np.array([0, -1, 2, -2]), np.array([1, 0, 1, 0]))


def test_all_held_out_recordings_are_excluded_and_all_candidates_scored(monkeypatch):
    records = [candidates(i, s) for i, s in enumerate("abcc")]

    def fit(model, x, y, groups):
        assert not model.early_stopping
        assert groups.tolist() == ["a", "a", "b", "b"]
        assert x[:, 0].tolist() == [0, 0, 1, 1] and y.tolist() == [0, 2, 0, 2]
        return DummyClassifier().fit(x, y)

    monkeypatch.setattr(ecg, "fit_model", fit)
    p = ecg.classify_fold(records, "c", 2)
    assert sorted(p) == ["2", "3"]
    for scores in p.values():
        np.testing.assert_array_equal(scores, [[.5, 0, .5, 0]] * 4)
    records[-1] = replace(records[-1], y=np.full(4, -1))
    np.testing.assert_array_equal(ecg.classify_fold(records, "c", 2)["3"], p["3"])
    with pytest.raises(ValueError):
        ecg.classify_fold(records + records[:1], "c", 2)
    with pytest.raises(ValueError):
        replace(records[0], positions=np.array([0, 1, 1, 2]))


def test_nested_eeg_subject_isolation_and_fresh_models(monkeypatch):
    records = [events.Recording(s, str(i), np.full((6, 2), i),
                                np.array([0, -1, 1, 1, 0, 0]), ((2048, 4096),))
               for i, s in enumerate("abcd" + "d")]
    instances = []
    prototype = DummyClassifier()

    def fit(model, x, y, groups):
        assert model is not prototype and model not in instances
        assert "d" not in groups and (x < 3).all() and (y >= 0).all()
        assert len(y) == 5 * len(set(groups))
        instances.append(model)
        return model.fit(x, y)

    monkeypatch.setattr(events, "fit_model", fit)
    first, scores = events.outer_fold(records, "d", prototype)
    assert len(instances) == 4 and sorted(scores) == ["3", "4"]
    assert all(len(p) == 6 for p in scores.values())
    records[-1] = replace(records[-1], labels=np.zeros(6), events=())
    again, other = events.outer_fold(records, "d", prototype)
    assert first["selection"] == again["selection"]
    np.testing.assert_array_equal(scores["4"], other["4"])
    assert fixed_tree(binary=True).early_stopping is False


def test_snapshot_integrity_and_alignment(tmp_path, monkeypatch):
    r = events.Recording("a", "a/file", np.zeros((2, 52)), np.array([0, 1]), ())
    monkeypatch.setattr(eeg, "load_pilot", lambda *args: ([r], {}))
    shard = tmp_path / "file.npz"
    manifest = tmp_path / "manifest.json"

    def snapshot(start):
        np.savez(shard, x=np.ones((2, 52)), record=r.record, subject=r.subject, start=start)
        manifest.write_text(json.dumps(dict(schema=EEGStream.schema, quality_sha256="q",
                            shards={r.record: hashlib.sha256(shard.read_bytes()).hexdigest()})))
        return hashlib.sha256(manifest.read_bytes()).hexdigest()

    def load(digest):
        return eeg.load_snapshot(None, None, "q", tmp_path, digest)

    digest = snapshot([0, 1024])
    assert load(digest)[0][0].features.min() == 1
    with pytest.raises(ValueError, match="digest"):
        load("wrong")
    shard.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="shard"):
        load(digest)
    with pytest.raises(ValueError, match="alignment"):
        load(snapshot([0, 1025]))


@pytest.mark.parametrize("fs", [256, 360])
def test_raw_profiles_are_centered_and_ignore_incomplete_tail(fs):
    t = np.arange(4 * fs) / fs
    wave = np.r_[np.sin(2 * np.pi * t), np.sin(20 * np.pi * t), 999.]
    x = descriptors(wave[None, :] + 3, fs)
    assert x.shape == (2, 4)
    np.testing.assert_allclose(x[:, 0], np.sqrt(.5))
    np.testing.assert_allclose(x[:, 3], [1., 0.], atol=1e-6)
    summary, patients = profiles({"a": [x], "b": [x, x]})
    assert summary["windows"] == 6 and patients["a"]["shift"]["train_rows"] == 4
    assert patients["b"]["shift"]["test_rows"] == 4


def test_event_profile_uses_decision_clock_and_label_mask_separately():
    record = events.Recording("a", "file", np.ones((5, 52)), np.array([0, -1, 1, 1, -1]),
                              ((2048, 5120),))
    p = eeg.score_profile([record], {"file": np.array([.1, .7, .5, .6, 1.])})
    assert p["calibration"]["rows"] == 3
    assert p["events"] == [dict(duration_s=12., decisions=3, peak=.7, above_099=0)]
