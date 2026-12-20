"""Part 9 input, waveform, score and causal replay contracts."""
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pytest

from biomed import demo
from biomed.datasets import BonnEEGDataset
from biomed.inference import (MAX_BYTES, MAX_VALUES, predict_classes, predict_proba,
                              read_signal_text)
from tests.test_mitbih import write_record


def csv(rows):
    stream = StringIO()
    np.savetxt(stream, rows, delimiter=",", fmt="%.17g")
    return stream.getvalue()


def upload(kind, text, **overrides):
    spec = demo.CONTRACTS[kind]
    options = dict(fs=spec.fs, unit=spec.unit, channel=spec.channel, complete=True)
    return demo.uploaded_record(kind, text, **{**options, **overrides})


def bundle(kind):
    path = Path(__file__).resolve().parents[1] / "models" / (demo.CONTRACTS[kind].experiment + ".joblib")
    return demo.reviewed_bundle(kind, path.read_bytes())


@pytest.mark.parametrize("kind", ["EEG", "ECG"])
def test_verify_before_deserializing(kind, monkeypatch):
    monkeypatch.setattr(demo, "load_bundle", lambda *_: pytest.fail("untrusted load"))
    with pytest.raises(ValueError, match="Unrecognized"):
        demo.reviewed_bundle(kind, b"wrong bytes")


@pytest.mark.parametrize("kind", ["EEG", "ECG"])
@pytest.mark.parametrize("change", [{"fs": 250}, {"fs": np.nan}, {"channel": "V1"}, {"unit": "V"}])
def test_incompatible_metadata(kind, change):
    with pytest.raises(ValueError, match="Expected"):
        upload(kind, "0", **change)


@pytest.mark.parametrize("text", [
    "", "1,2\n3,4", "1,2\n3", "0\n\n1", "1,,2", "1; ;3", "3,",
    "name\n1", "1.2.3", "NaN", "1e999", "0" * 65, "1 " * 179,
    "1 " * 178, "1e13 " + "1 " * 177, "1 " * (MAX_VALUES + 1),
])
def test_reject_unsafe_eeg(text):
    with pytest.raises(ValueError):
        upload("EEG", text)


def test_bytes_and_encoding():
    with pytest.raises(ValueError, match="2 MiB"):
        read_signal_text(BytesIO(b"0" * (MAX_BYTES + 1)))
    with pytest.raises(UnicodeDecodeError):
        read_signal_text(BytesIO(b"\xff"))


@pytest.mark.parametrize("delimiter", ["\t\t", "\t ;", " ; \t", "\n\n", "\r\r", "\x0b"])
def test_missing_cells_do_not_collapse_to_valid_eeg(delimiter):
    with pytest.raises(ValueError):
        upload("EEG", "1" + delimiter + "2 " + "1 2 " * 88)


def test_whole_trace_checks_include_unused_tail():
    with pytest.raises(ValueError, match="magnitude"):
        upload("EEG", "1 2 " * 2048 + "1e13")


def test_windows_text_and_maximum_eeg_upload():
    # 1,123 complete windows under the 200,000-value limit.
    text = "1\t2\t" * (1123 * 89)
    text = text[:-1].ljust(MAX_BYTES - 2) + "\r\n"
    record = upload("EEG", read_signal_text(BytesIO(text.encode())))
    assert record.rows.shape == (1123, 178)
    assert not record.preview_reason


def test_overlapping_beats_require_identical_filtered_context():
    # A shift of 150 samples implies that two 200-sample beats share 50 values.
    signal = np.arange(1700) % 79
    data = np.array([np.r_[signal[i:i+200], 150, 150] for i in range(0, 1501, 150)])
    assert not upload("ECG", csv(data)).preview_reason
    data[1, 1] += 1
    bad = upload("ECG", csv(data))
    assert "Overlapping" in bad.preview_reason
    with pytest.raises(ValueError, match="Overlapping"):
        demo.score_record({}, bad)


def test_fractional_rr_cannot_round_to_an_integer_before_validation():
    x = demo.example("ECG").rows.astype(float)
    x[0, -2] += 1e-7
    with pytest.raises(ValueError, match="whole samples"):
        upload("ECG", csv(x))


def test_forest_serves_without_per_session_worker_pools():
    assert bundle("EEG")["model"].n_jobs == 1


@pytest.mark.parametrize("reshape", [(1, -1), (-1, 1)])
def test_eeg_loader_and_upload_parity(tmp_path, reshape):
    x = np.arange(4097) % 101
    (tmp_path / "F").mkdir()
    np.savetxt(tmp_path / "F/f.txt", x)
    rows, _, _ = BonnEEGDataset(root=tmp_path, sets=["F"]).load()
    session = upload("EEG", csv(x.reshape(reshape)))
    np.testing.assert_array_equal(session.rows, rows)
    assert session.tail == 3
    model = bundle("EEG")
    proba, pred = demo.score_record(model, session)
    np.testing.assert_array_equal(pred, predict_classes(model, rows))
    np.testing.assert_allclose(proba, predict_proba(model, rows))


def test_sparse_positive_survives_without_averaging():
    model = bundle("EEG")
    rows = demo.example("EEG").rows
    values = np.vstack([rows[0], rows[5], rows[0]])
    scores, decisions = demo.score_record(model, upload("EEG", csv(values.ravel())))
    assert scores[:, 1].mean() < .5
    assert decisions.tolist() == [0, 1, 0]


def test_wfdb_context_parity(tmp_path):
    root = tmp_path / "wfdb"
    pairs = [(200 + i * 250 + i % 3, "N") for i in range(15)]
    write_record(root, "100", pairs)
    local, labels = demo.local_ecg(root, "100")
    assert len(labels) == 13
    assert not list(tmp_path.glob("beats_cache*"))
    loaded = upload("ECG", csv(local.rows))
    assert not loaded.preview_reason
    np.testing.assert_array_equal(loaded.rows, local.rows)
    model = bundle("ECG")
    scores, decisions = demo.score_record(model, loaded)
    groups = np.repeat("100", len(labels))
    np.testing.assert_allclose(scores, predict_proba(model, local.rows, groups=groups))
    np.testing.assert_array_equal(decisions, predict_classes(model, local.rows, groups=groups))
    with pytest.raises(ValueError, match="DS2"):
        demo.local_ecg(root, "201")


def test_offline_schema_cannot_be_swapped():
    with pytest.raises(ValueError, match="incompatible"):
        demo.score_record(bundle("EEG"), demo.example("ECG"))


def test_invalid_features_cannot_reach_model(monkeypatch):
    model = bundle("EEG")
    data = demo.example("EEG")
    monkeypatch.setattr(model["features"], "transform",
                        lambda x, groups: np.full((len(x), 21), np.nan))
    with pytest.raises(ValueError, match="features"):
        demo.score_record(model, data)


@pytest.mark.parametrize("case", ["missing", "short", "partial", "discontinuous"])
def test_preview_cannot_score(case):
    x = demo.example("ECG").rows.copy()
    if case == "missing":
        x = x[:, :200]
    elif case == "short":
        x = x[:10]
    elif case == "discontinuous":
        x[3, -1] += 1
    data = upload("ECG", csv(x), complete=case != "partial")
    assert data.preview_reason
    with pytest.raises(ValueError):
        demo.score_record({}, data)


@pytest.mark.parametrize("rr", [0, -1, 2.5, 2**25, np.nan, np.inf])
def test_invalid_rr(rr):
    x = demo.example("ECG").rows.copy()
    x[0, -2] = rr
    with pytest.raises(ValueError):
        upload("ECG", csv(x))


@pytest.mark.parametrize("text", ["0 " * 201, "1 " * 200 + "\n2 3",
                                   "1 " * 200, "1\n" * 202, "1 " * 199 + "1e999"])
def test_invalid_beat_rows(text):
    with pytest.raises(ValueError):
        upload("ECG", text)


def test_score_dispersion():
    scores = np.array([[.25] * 4, [1., 0, 0, 0], [.2, .5, .2, .1]])
    gap, entropy = demo.dispersion(scores)
    np.testing.assert_allclose(gap, [0, 1, .3])
    np.testing.assert_allclose(entropy[:2], [1, 0])
    assert 0 < entropy[2] < 1
    for bad in ([[0, 0]], [[np.nan, 1]], [[1]]):
        with pytest.raises(ValueError):
            demo.dispersion(bad)


@pytest.mark.parametrize("kind", ["EEG", "ECG"])
def test_replay_prefix_and_delivery(kind, monkeypatch):
    monkeypatch.setattr(demo, "load_bundle", lambda *_: pytest.fail("offline inference"))
    x, fs, events = demo.replay(kind, 8)
    full, _, longer = demo.replay(kind, 12, block=17)
    assert events
    np.testing.assert_array_equal(x, full[:len(x)])
    expected = [f for f, _ in longer if f.available_at <= 8 * fs]
    assert len(expected) == len(events)
    for (frame, end), ref in zip(events, expected):
        assert frame.anchor < frame.available_at <= end <= 8 * fs
        assert end - frame.available_at < 64
        assert (frame.anchor, frame.available_at) == (ref.anchor, ref.available_at)
        np.testing.assert_allclose(frame.features, ref.features, atol=1e-10)
    if kind == "EEG":
        assert demo.replay(kind, 3)[2] == []
        assert [f.available_at for f, _ in events] == [1024, 2048]
