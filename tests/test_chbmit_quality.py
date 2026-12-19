"""Scientific controls for the offline CHB-MIT quality index."""
import hashlib
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import wfdb

from biomed.datasets import chbmit_quality as qc


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_flat_run_and_jump_cross_batch_boundary():
    x = np.arange(qc.WIDTH * 2, dtype=np.float32) % 20
    x[qc.WIDTH - 100:qc.WIDTH + 156] = 2
    assert qc.channel_quality(x, -800, 800)["flags"].tolist() == [1, 1]
    x = np.tile(np.arange(qc.WIDTH, dtype=np.float32) % 20, 2)
    x[qc.WIDTH:] += 300
    assert qc.channel_quality(x, -800, 800)["flags"].tolist() == [0, 8]


def test_rail_range_step_and_flat_are_distinct():
    x = np.zeros(2 * qc.WIDTH, dtype=np.float32)
    x[qc.WIDTH] = 800
    x[qc.WIDTH + 1] = -800
    result = qc.channel_quality(x, -800, 800)
    assert result["flags"].tolist() == [1, 1 | 2 | 4 | 8]
    assert np.isfinite(result["line_fraction"]).all()


def test_line_noise_and_no_future_batch_dependency():
    t = np.arange(qc.WIDTH) / qc.FS
    wave = 40 * np.sin(2 * np.pi * 60 * t)
    signal = np.tile(wave, 65)
    signal[:qc.WIDTH] = 40 * np.sin(2 * np.pi * 10 * t)
    signal[-qc.WIDTH:] = wave / 100
    before = qc.channel_quality(signal, -800, 800)
    assert before["flags"].tolist() == [0] + [16] * 63 + [0]
    signal[-qc.WIDTH:] = 0
    after = qc.channel_quality(signal, -800, 800)
    for name in before:
        np.testing.assert_array_equal(before[name][:-1], after[name][:-1])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_bad_samples_are_not_background(value):
    x = np.zeros(qc.WIDTH)
    x[10] = value
    with pytest.raises(ValueError, match="Invalid signal"):
        qc.channel_quality(x, -1, 1)


def test_real_wfdb_codec_and_single_sample_disagreement(tmp_path):
    record = "chb01/chb01_01.edf"
    key = record + ".seizures"
    path = tmp_path / key
    path.parent.mkdir()
    ann = wfdb.Annotation(record_name="fixture", extension="seizures",
                          sample=np.array([0, 256, 512, 1024]), symbol=["[", "]", "[", "]"])
    # The WFDB writer disallows dots in the stem, while release files use .edf.seizures.
    written = tmp_path / "fixture.seizures"
    wfdb.write_annotations(written, ann)
    path.write_bytes(written.read_bytes())
    row = {"record": record, "annotation": "seizure", "intervals_s": [[0, 1], [2, 4]]}
    assert qc.verified_events(row, tmp_path, {key: _digest(path)}, 1024) == [[0, 256], [512, 1024]]
    ann.sample[2] += 1
    wfdb.write_annotations(written, ann)
    path.write_bytes(written.read_bytes())
    with pytest.raises(ValueError, match="disagree"):
        qc.verified_events(row, tmp_path, {key: _digest(path)}, 1024)
    with pytest.raises(ValueError, match="altered"):
        qc.verified_events(row, tmp_path, {key: "wrong"}, 1024)
    with pytest.raises(ValueError, match="Unexpected sidecar"):
        qc.verified_events(dict(row, annotation="zero_declared", intervals_s=[]), tmp_path, {}, 1024)


@pytest.mark.parametrize("times,markers", [
    ([], []), ([1], ["["]), ([1, 2], ["]", "["]), ([0, 0], ["[", "]"]),
    ([-1, 5], ["[", "]"]), ([0, 5, 4, 8], ["[", "]", "[", "]"]), ([2, 11], ["[", "]"]),
])
def test_rejects_malformed_annotations(times, markers, tmp_path, monkeypatch):
    path = tmp_path / "fake.seizures"
    path.write_bytes(b"fixture")
    ann = SimpleNamespace(symbol=markers, sample=np.asarray(times, dtype=int))
    monkeypatch.setattr(wfdb, "read_annotations", lambda _: ann)
    with pytest.raises(ValueError, match="event"):
        qc.read_events(path, _digest(path), 10)


def test_missing_is_not_zero(tmp_path):
    row = {"record": "x.edf", "annotation": "zero_declared", "intervals_s": []}
    assert qc.verified_events(row, tmp_path, {}, 256) == []
    with pytest.raises(ValueError, match="Unresolved"):
        qc.verified_events(dict(row, annotation="unknown"), tmp_path, {}, 256)
    with pytest.raises(ValueError, match="Missing"):
        qc.verified_events(dict(row, annotation="seizure", intervals_s=[[0, 1]]),
                           tmp_path, {"x.edf.seizures": "x"}, 256)


def test_half_open_overlaps_and_unwindowed_tail():
    starts, ends, overlap = qc.window_grid(3 * 1024 + 128, [[0, 10], [512, 1024], [2048, 3200]])
    assert starts.tolist() == [0, 1024, 2048]
    assert ends.tolist() == [1024, 2048, 3072]
    assert overlap.tolist() == [522, 0, 1024]


def test_relative_timeline_preserves_gaps_and_case_boundaries():
    def item(case, start, gap):
        time = datetime(2000, 1, 1) + timedelta(seconds=start)
        return case, time, {}, None, {"duration_s": 9}, {"gap_s": gap}

    first = item("chb01", 0, None)
    records = [item("chb21", 100, None), item("chb01", 12, 3), first]
    assert [(t, g) for t, g, *_ in qc._chronology(records)] == [(0, None), (3072, 768), (0, None)]
    with pytest.raises(ValueError, match="Overlapping"):
        list(qc._chronology([first, item("chb01", 8, 0)]))
    with pytest.raises(ValueError, match="chronology"):
        list(qc._chronology([first, item("chb01", 12, 0)]))


@pytest.mark.parametrize("alter", ["digest", "identity", "timing", "labels", "nonfinite"])
def test_feature_integrity_before_indexing(tmp_path, alter):
    path = tmp_path / "features.npz"
    row = {"record": "a", "subject": "chb01", "intervals_s": []}
    data = dict(features=np.ones((2, 52)), labels=[0, 0], record="a", subject="chb01",
                start_sample_256hz=[0, 1024])
    if alter == "identity":
        data["subject"] = "chb02"
    if alter == "timing":
        data["start_sample_256hz"].reverse()
    if alter == "labels":
        data["labels"][1] = 1
    if alter == "nonfinite":
        data["features"][0, 0] = np.nan
    np.savez(path, **data)
    archive = {"shard_sha256": "incorrect" if alter == "digest" else _digest(path)}
    with pytest.raises(ValueError, match="checksum|alignment"):
        qc.verify_features(path, archive, row, np.array([0, 1024]))
