"""Synthetic external transport controls. No data downloads or credentials."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import firwin, lfilter

from biomed.datasets import external as ext
from biomed.evaluation import external as study
from biomed.evaluation.chbmit_events import Recording
from scripts.fetch_external_pilot import fetch


def test_protocol_fingerprint():
    from scripts.eval_external_pilot import PLAN, ROOT
    import hashlib
    text = (ROOT / "docs/EXTERNAL_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == PLAN


def test_untrusted_or_changed_archive(tmp_path):
    with pytest.raises(ValueError, match="inventory"):
        (tmp_path / "inc_SHA256SUMS.txt").write_text("untrusted")
        ext.inventory(tmp_path, "inc")
    (tmp_path / "data").write_bytes(b"original")
    with pytest.raises(ValueError, match="Unverified"):
        ext.verify(tmp_path, {"data": "bad"}, ["data"])
    with pytest.raises(ValueError, match="Existing"):
        fetch(tmp_path / "data", "offline", "bad")
    assert (tmp_path / "data").read_bytes() == b"original"


def test_first_excerpt_of_each_holter_and_no_missing_records():
    groups = np.array_split(np.arange(1, 76), 32)
    text = "\n".join(f"patient {i}\n" + " ".join(f"I{j:02}" for j in g)
                     for i, g in enumerate(groups, 1))
    ids = ext.holters(text)
    assert len(set(ids.values())) == 32
    assert ids["I01"] == 1 and ids["I04"] == 2 and "I02" not in ids
    with pytest.raises(ValueError):
        ext.holters(text.replace("I02", "I01"))
    with pytest.raises(ValueError):
        ext.holters(text.replace("patient 4", "patient 3"))


def test_harmonized_montage_is_ordered_and_verified():
    names = list(reversed(ext.ELECTRODES))
    names.remove("O1")
    names.insert(4, "O1")
    names = ["T3" if s == "T7" else s for s in names]
    labels = ["EEG " + s for s in names]
    text = "\n".join(f"Channel {i}: {s if i != 5 else '1'}" for i, s in enumerate(names, 1))
    ordered = ext.montage(labels, text)
    assert ordered[ext.ELECTRODES.index("T7")] == "EEG T3"
    assert ordered[ext.ELECTRODES.index("O1")] == "EEG O1"
    for broken in (labels[:-1], labels + ["EEG T7"], labels[::-1]):
        with pytest.raises(ValueError):
            ext.montage(broken, text)


def seizure_text():
    return ("PN00\nData Sampling Rate: 512 Hz\nFile name: PN00-4.edf\n"
            "Registration start time: 23.59.50\nRegistration end time: 00.00.11\n"
            "Seizure start time: 23.59.59\nSeizure end time: 00.00.04")


def test_siena_midnight_common_clock_and_tail():
    seconds, events, delta = ext.siena_clock("PN00-4", seizure_text(), "23.59.50", 41)
    assert (seconds, events, delta) == (20, ((9 * 256, 14 * 256),), 20)
    with pytest.raises(ValueError, match="clocks"):
        ext.siena_clock("PN00-4", seizure_text(), "23.59.51", 41)
    with pytest.raises(ValueError, match="clocks"):
        ext.siena_clock("PN00-4", seizure_text(), "23.59.50", 40)


@pytest.mark.parametrize("old,new", [("00.00.04", "00.00.11"), ("00.00.04", "23.59.59"),
                                     ("PN00-4.edf", "PN00-3.edf"), ("512", "128")])
def test_unscorable_annotation_fails_closed(old, new):
    with pytest.raises(ValueError):
        ext.siena_clock("PN00-4", seizure_text().replace(old, new), "23.59.50", 41)


def test_decimation_matches_one_pass_and_keeps_causal_history():
    n = len(ext.ELECTRODES)
    raw = np.random.default_rng(42).integers(-100, 100, size=(36, n*512), dtype=np.int16)
    layout = [(slice(i*512, (i+1)*512), 0, 1, 0, "uV") for i in range(n)]
    x = np.concatenate(list(ext.siena_blocks(raw, layout, 36)), axis=1)
    assert x.shape == (18, 36 * 256)
    src = raw.reshape(36, n, 512).transpose(1, 0, 2).reshape(n, -1)
    lead = src[ext.ELECTRODES.index("FP1")] - src[ext.ELECTRODES.index("F7")]
    expected = lfilter(firwin(63, 100, fs=512, window=("kaiser", 7.5)), [1.], lead)[1::2]
    np.testing.assert_allclose(x[0], expected, atol=1e-10)
    raw[33:] = 0
    changed = np.concatenate(list(ext.siena_blocks(raw, layout, 36)), axis=1)
    np.testing.assert_array_equal(x[:, :33*256], changed[:, :33*256])


def test_buffered_ii_no_extrapolation():
    signal = np.arange(514.)
    x = ext.interpolate_ii(signal)
    assert len(x) == 719 and x[-1] < signal[-1]
    assert x[360] == 257
    signal[258:] = -100.
    np.testing.assert_array_equal(ext.interpolate_ii(signal)[:361], x[:361])
    with pytest.raises(ValueError):
        ext.interpolate_ii([0, np.nan])


def test_incart_header_and_identity(monkeypatch):
    header = SimpleNamespace(fs=257, comments=["patient 1"], sig_name=["I", "II"],
                             units=["mV", "mV"], p_signal=np.zeros((462600, 12), dtype=np.int8))
    monkeypatch.setattr(ext.wfdb, "read_record", lambda *a, **k: header)
    assert len(ext.incart_signal("x", "incart_1")) == 647999
    with pytest.raises(ValueError):
        ext.incart_signal("x", "incart_2")
    header.sig_name = ["II", "II"]
    with pytest.raises(ValueError):
        ext.incart_signal("x", "incart_1")


def test_label_mapping_preserves_unknown_beats_and_clock(monkeypatch):
    ann = SimpleNamespace(sample=[0, 257, 514, 771, 1028], symbol=["+", "N", "V", "Q", "n"])
    monkeypatch.setattr(ext.wfdb, "read_annotations", lambda *a, **k: ann)
    t, y, unknown, outside = ext.incart_references("x")
    assert outside == []
    assert t.tolist() == [360, 720, 1080, 1440]
    assert y.tolist() == [0, 2, -2, -2] and unknown == {"Q": 1, "n": 1}
    ann.symbol[1] = "?"
    with pytest.raises(ValueError):
        ext.incart_references("x")


def test_pre_start_exclusions_are_exact_and_never_clipped(monkeypatch):
    ann = SimpleNamespace(sample=[-15, 257], symbol=["V", "N"])
    monkeypatch.setattr(ext.wfdb, "read_annotations", lambda *a, **k: ann)
    times, labels, _, outside = ext.incart_references("I35")
    assert times.tolist() == [360] and labels.tolist() == [0] and outside == ["V"]
    with pytest.raises(ValueError, match="pre-start"):
        ext.incart_references("I44")
    ann.sample[1] = -1
    with pytest.raises(ValueError, match="outside"):
        ext.incart_references("I35")


def test_target_never_enters_fit_and_overlap_rejected(monkeypatch):
    source = [Recording(s, s + "_r", np.full((3, 52), value), np.array([0, 1, -1]), ())
              for s, value in (("x", 1), ("y", 2))]
    seen = []

    def spy(model, x, y, groups):
        assert x[:, 0].tolist() == [1, 1, 2, 2] and y.tolist() == [0, 1, 0, 1]
        assert groups.tolist() == ["x", "x", "y", "y"]
        seen.append(model)
        return SimpleNamespace(n_iter_=40)

    monkeypatch.setattr(study, "fit_model", spy)
    for targets in ({"new": "y"}, {"x_r": "other"}, {"a": "z", "b": "z"}, {}):
        with pytest.raises(ValueError, match="identities"):
            study.fit_source(source, targets, eeg=True)
    _, _, audit = study.fit_source(source, {"new": "z"}, eeg=True)
    assert len(seen) == 1 and audit["fitted_rows"] == 4 and audit["excluded_rows"] == 2


class Frozen:
    classes_ = np.array([1, 0])

    def predict_proba(self, x):
        return np.tile([.9, .1], (len(x), 1))


def test_external_eeg_record_local_reset_and_no_future_frames():
    x = np.random.default_rng(1).normal(size=(18, 4096))
    a, p, decisions = study.replay_siena(Frozen(), "a", [x], 16)
    x[:, 2048:] *= 10
    b, _, _ = study.replay_siena(Frozen(), "b", [x[:, :179], x[:, 179:]], 16)
    np.testing.assert_allclose(a[:2], b[:2], atol=1e-10)
    assert np.all(p == .9) and decisions.all()
    with pytest.raises(ValueError, match="exposure"):
        study.replay_siena(Frozen(), "a", [x], 20)


def test_detection_misses_extras_and_no_candidates():
    frames = [SimpleNamespace(anchor=t) for t in (46, 300, 500)]
    times, labels = np.array([100, 200, 300]), np.array([0, 2, -2])
    y, scores, detector = study.score_incart(frames, np.eye(4)[:3], times, labels)
    assert y.tolist() == [0, -2, -1] and detector["matched"] == 2
    cm = np.asarray(scores["matrix"])
    assert cm[0, 0] == cm[2, 4] == cm[4, 2] == 1 and cm.sum() == 3
    _, missed, det = study.score_incart([], np.empty((0, 4)), times, labels)
    assert det["precision"] is None and det["sensitivity"] == 0
    assert missed["macro_nsvf"] == 0 and missed["v_recall"] == 0


def test_patient_bootstrap_support_and_unequal_volume():
    a, b = np.zeros((2, 5, 5), dtype=int)
    a[2, 2] = 9
    b[2, 4] = 1
    r = study.ecg_statistics({"first": a, "second": b}, draws=200)
    v = r["metrics"]["V_recall"]
    assert v["patient"]["estimate"] == .5 and v["pooled"]["estimate"] == .9
    assert r["metrics"]["S_recall"]["patient"]["valid"] == 0
    assert r["metrics"]["S_recall"]["pooled"]["interval"] is None
    assert r["metrics"]["V_precision"]["patient"]["valid"] < 200


def test_target_reference_perturbation_preserves_all_predictions(monkeypatch, tmp_path):
    class Model:
        classes_ = np.array([3, 0, 1, 2])

        def predict_proba(self, x):
            return np.tile([.1, .6, .2, .1], (len(x), 1))

    signal = np.zeros(3600)
    signal[360::360] = 2.
    monkeypatch.setattr(study, "incart_signal", lambda path, subject: signal)
    cohort = {"A": "external_a", "B": "external_b"}
    model = Model()
    frames, x, _ = study.replay_incart(model, "A", signal)
    assert len(frames) >= 2
    labels = np.zeros(len(frames), dtype=int)
    times = np.array([f.anchor for f in frames])
    monkeypatch.setattr(study, "incart_references", lambda path: (times, labels, {}, []))
    a, _, before = study.evaluate_incart(tmp_path, cohort, model, x)
    labels[:] = 2
    b, _, after = study.evaluate_incart(tmp_path, cohort, model, x)
    assert a["matrix"] != b["matrix"]
    for key in ("_anchor", "_available_at", "_proba"):
        np.testing.assert_array_equal(before["A" + key], before["B" + key])
        np.testing.assert_array_equal(before["A" + key], after["A" + key])


def test_verified_download_resumes_without_overwriting(monkeypatch, tmp_path):
    import hashlib
    from scripts import fetch_external_pilot as download
    dest = tmp_path / "r.dat"
    partial = tmp_path / "r.dat.part"
    partial.write_bytes(b"abc")
    seen = []

    def chunk(url, start, end, size):
        seen.append((start, end, size))
        return b"def"

    monkeypatch.setattr(download, "read_chunk", chunk)
    for _ in range(2):
        fetch(dest, "offline", hashlib.sha256(b"abcdef").hexdigest(), 6)
    assert dest.read_bytes() == b"abcdef" and seen == [(3, 5, 6)]
