"""Future perturbation and state-boundary controls, independent of biosignal files."""
import numpy as np
import pytest
from scipy.signal import butter, firwin, lfilter, sosfilt, sosfilt_zi

from biomed.datasets.chbmit import COMMON_18_CHANNELS
from biomed.evaluation.causal_replay import beat_summary, match_beats, mlii_index
from biomed.features.eeg_multichannel import MultiChannelEEGFeatures
from biomed.streaming import ECGStream, EEGStream, Frame
from biomed.streaming_inference import EEGDetector


EEG = dict(fs=256, channels=COMMON_18_CHANNELS, unit="uV")
ECG = dict(fs=360, lead="MLII", unit="mV")


def _eeg():
    return np.random.default_rng(42).normal(size=(18, 4096 + 37))


def _ecg():
    x = np.zeros(5400)
    for center in range(310, 5400, 360):
        x[center - 8:center + 9] = np.exp(-np.arange(-8, 9) ** 2 / 12)
    return x[None]


def _feed(processor, x, sizes, start=0):
    frames = []
    pos = 0
    j = 0
    while pos < x.shape[1]:
        block = x[:, pos:pos + sizes[j % len(sizes)]]
        frames.extend(processor.push("r", start + pos, block))
        pos += block.shape[1]
        j += 1
    return frames


def _equal(left, right):
    assert len(left) == len(right) > 0
    for a, b in zip(left, right):
        assert (a.record, a.anchor, a.available_at, a.warmup, a.schema) == (
            b.record, b.anchor, b.available_at, b.warmup, b.schema)
        np.testing.assert_allclose(a.features, b.features, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind,kwargs,source", [(EEGStream, EEG, _eeg), (ECGStream, ECG, _ecg)])
@pytest.mark.parametrize("sizes", [[1], [51, 1024, 3, 5, 800], [257, 359, 1031]])
def test_block_invariance_and_clocks(kind, kwargs, source, sizes):
    x = source()
    before = x.copy()
    single = kind("r", **kwargs).push("r", 0, x)
    stream = kind("r", **kwargs)
    blocks = _feed(stream, x, sizes)
    _equal(single, blocks)
    assert all(f.anchor < f.available_at <= x.shape[1] for f in blocks)
    assert stream.next_sample == x.shape[1]
    np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize("kind,kwargs,source", [(EEGStream, EEG, _eeg), (ECGStream, ECG, _ecg)])
def test_extreme_future_change_at_exact_decision_boundary(kind, kwargs, source):
    x = source()
    original = kind("r", **kwargs).push("r", 0, x)
    stop = original[1].available_at
    x[:, stop:] = 1e4 * np.random.default_rng(52).normal(size=x[:, stop:].shape)
    changed = kind("r", **kwargs).push("r", 0, x)
    _equal(original[:2], [f for f in changed if f.available_at <= stop])
    _equal(original[:2], kind("r", **kwargs).push("r", 0, x[:, :stop]))


@pytest.mark.parametrize("kind,kwargs,source", [(EEGStream, EEG, _eeg), (ECGStream, ECG, _ecg)])
def test_reset_drops_partial_windows_filters_rhythm_and_history(kind, kwargs, source):
    x = source()
    stream = kind("r", **kwargs)
    stream.push("r", 0, -x)
    start = x.shape[1] + 21
    for record, pos in [("other", x.shape[1]), ("r", 0), ("r", start)]:
        with pytest.raises(ValueError, match="Reset"):
            stream.push(record, pos, x)
    stream.reset("r", start)
    actual = _feed(stream, x, [77, 45], start)
    fresh = kind("r", **kwargs)
    fresh.reset("r", start)
    _equal(actual, fresh.push("r", start, x))
    assert actual[0].warmup and actual[0].anchor >= start


def test_eeg_forward_reference_and_odd_decimation_phase():
    x = _eeg()
    sos = butter(3, [.5, 40], fs=256, btype="bandpass", output="sos")
    fir = firwin(63, 52, fs=256, window=("kaiser", 7.5))
    y = np.stack([sosfilt(sos, row, zi=sosfilt_zi(sos) * row[0])[0] for row in x])
    y = lfilter(fir, [1.], y)[:, 1:4096:2]
    ref = MultiChannelEEGFeatures().transform(np.stack(np.split(y, 4, axis=1)))
    actual = _feed(EEGStream("r", **EEG), x, [99, 2, 1, 257])
    assert [f.available_at for f in actual] == [1024, 2048, 3072, 4096]
    assert [f.warmup for f in actual] == [True, False, False, False]
    np.testing.assert_allclose(np.stack([f.features for f in actual]), ref, atol=1e-10)


def test_eeg_alias_rejection_and_no_impulse_precursor():
    t = np.arange(4096) / 256
    def output(freq):
        x = np.tile(np.sin(2 * np.pi * freq * t), (18, 1))
        return EEGStream("r", **EEG).push("r", 0, x)[-1].features[0]
    assert output(90) < output(10) * .001
    x = np.zeros((18, 2048))
    x[:, 1024] = 100
    a, b = EEGStream("r", **EEG).push("r", 0, x)
    assert not a.features.any() and b.features[0] > 0


def test_ecg_no_annotation_or_next_rr_and_bounded_history():
    stream = ECGStream("r", **ECG)
    rows = _feed(stream, _ecg(), [36])
    assert len(rows) == 15
    assert [f.warmup for f in rows[:3]] == [True, True, False]
    np.testing.assert_allclose(rows[0].features[:3], [0, 0, 0])
    np.testing.assert_allclose(rows[-1].features[:3], [1, 1, 8])
    assert all(1 <= f.available_at - f.anchor <= 65 for f in rows)
    assert len(stream._history) <= 155 and len(stream._rr) == 8
    assert ECGStream("r", **ECG).push("r", 0, np.zeros((1, 1000))) == []


@pytest.mark.parametrize("bad", [np.full((1, 5), np.inf), np.array([3]), np.empty((1, 0)),
                                 np.zeros((2, 90)), np.full((1, 10), np.nan)])
def test_bad_input_does_not_consume_samples(bad):
    stream = ECGStream("r", **ECG)
    with pytest.raises(ValueError):
        stream.push("r", 0, bad)
    assert stream.next_sample == 0


@pytest.mark.parametrize("names,units,fs", [
    (["V1"], ["mV"], 360), (["MLII"], ["mV"], 250), (["MLII"], ["uV"], 360),
    (["MLII", "MLII"], ["mV", "mV"], 360)])
def test_ecg_no_fallback(names, units, fs):
    with pytest.raises(ValueError):
        mlii_index(names, units, fs)
    assert mlii_index(["V5", "MLII"], ["mV", "mV"], 360) == 1


def test_strict_source_configuration():
    with pytest.raises(ValueError):
        EEGStream("r", **{**EEG, "channels": COMMON_18_CHANNELS[::-1]})
    with pytest.raises(ValueError):
        EEGStream("r", **{**EEG, "fs": 128})
    with pytest.raises(ValueError):
        ECGStream("r", **{**ECG, "lead": "V5"})
    with pytest.raises(ValueError):
        ECGStream("r", **ECG).reset("r", -1)


def test_matching_one_to_one_signed_delay_and_inclusive_boundary():
    rows = [Frame(ECGStream.schema, "r", a, a + 8, np.empty(0), False)
            for a in [100, 140, 400, 900]]
    delays, errors = match_beats(rows, [110, 454, 955])
    assert delays == [-2, -46] and errors == [-10, -54]
    assert beat_summary(3, 4, delays, errors)["missed"] == 1
    assert beat_summary(0, 0, [], [])["sensitivity"] is None
    with pytest.raises(ValueError):
        match_beats(rows, [90, 90])


def test_live_scores_and_alerts_cannot_see_future_or_cross_reset():
    x = _eeg()
    train = EEGStream("train", **EEG).push("train", 0, x)
    model = EEGDetector(train, [0, 1, -1, 1], ["p"] * 4, threshold=1e-12)
    with pytest.raises(ValueError, match="Reset"):
        model.push("r", 0, x)
    model.reset("r", **EEG)
    expected = model.push("r", 0, x)
    assert [row.notification for row in expected] == [False, True, False, False]
    assert [row.warning for row in expected] == [False, True, True, True]
    model.reset("r", **EEG)
    x[:, 2048:] *= -1000
    changed = _feed(model, x, [23, 71, 402])
    assert [row.notification for row in changed[:2]] == [False, True]
    np.testing.assert_allclose([d.score for d in changed[:2]], [d.score for d in expected[:2]])
    model.reset("r", start=5000, **EEG)
    assert not model.push("r", 5000, x[:, :1024])[0].warning


def test_detector_rejects_offline_features_and_wrong_modality():
    for values in (np.zeros((2, 52)), ECGStream("r", **ECG).push("r", 0, _ecg())[:2]):
        with pytest.raises(ValueError, match="causal EEG"):
            EEGDetector(values, [0, 1], ["p", "q"], threshold=.5)


def test_training_rejects_repeated_or_misattributed_frames():
    a, b = EEGStream("train", **EEG).push("train", 0, _eeg())[:2]
    with pytest.raises(ValueError, match="identity"):
        EEGDetector([a, a], [0, 1], ["p", "p"], threshold=.5)
    with pytest.raises(ValueError, match="identity"):
        EEGDetector([a, b], [0, 1], ["p", "q"], threshold=.5)
