"""Input and inference boundaries for the educational signal explorer.

Only pre-segmented, declared inputs are eligible for offline scoring. Never pass
uploaded bytes to joblib. Replay uses a different, forward-only feature schema.
"""
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
import re

import numpy as np
from scipy.special import entr

from .datasets.chbmit import COMMON_18_CHANNELS
from .datasets.eeg_bonn import SAMPLING_RATE, SEGMENT_LEN
from .datasets.mitbih import DS2, FS, POST, PRE, MITBIHDataset, _bandpass
from .evaluation.probabilities import model_proba, validate_proba
from .inference import _check_size, check_uploaded_waveforms, load_bundle
from .streaming import ECGStream, EEGStream


@dataclass(frozen=True)
class Contract:
    experiment: str
    digest: str
    fs: float
    unit: str
    channel: str
    width: int
    features: int
    classes: tuple


CONTRACTS = {
    "EEG": Contract("eeg_random_forest",
                    "7333cc2b1daa8f53c81927ba582c4f16a7cbbff55bfecf1f58e52f5baafa5c18",
                    SAMPLING_RATE, "Bonn native scale", "Single channel", SEGMENT_LEN,
                    21, ("Other", "Ictal")),
    "ECG": Contract("ecg_hist_gb_rich_ds1_cv",
                    "1ad6a431227382bfe3f7d10c956b98e90ccf77d087b274eb43d6faff2041802c",
                    FS, "mV", "MLII", PRE + POST + 2, 90, ("N", "S", "V", "F")),
}


@dataclass(frozen=True)
class Recording:
    """One recording in time order. Preview-only waveforms cannot reach a model."""
    kind: str
    rows: np.ndarray
    record: str
    preview_reason: str = ""
    tail: int = 0


def reviewed_bundle(kind, blob):
    """Check the exact bytes of a bundled repository model before deserialization."""
    spec = CONTRACTS[kind]
    if hashlib.sha256(blob).hexdigest() != spec.digest:
        raise ValueError("Unrecognized model file. Restore the reviewed repository bundle.")
    bundle = load_bundle(BytesIO(blob))
    model = bundle["model"]
    if (bundle["experiment"] != spec.experiment or bundle["segment_len"] != spec.width
            or model.n_features_in_ != spec.features
            or not np.array_equal(model.classes_, np.arange(len(spec.classes)))):
        raise ValueError("Incompatible model or input schema.")
    if kind == "EEG":
        # A cached forest serves concurrent sessions. Avoid a worker pool per request.
        model.set_params(n_jobs=1)
    return bundle


def _numeric_rows(text, kind):
    """Reject missing cells, ambiguous matrices and row wrapping before reshaping."""
    _check_size(text)
    values = []
    width = None
    for line in StringIO(text, newline=None):
        line = line.strip(" \n")
        if not line or re.search(r"^[,;\t]|[,;\t]$|[,;\t] *[,;\t]", line):
            raise ValueError("Empty row or missing value. Supply contiguous numeric samples.")
        if not re.fullmatch(r"[0-9eE+.,; \t-]+", line):
            raise ValueError("Use numeric rows only, without headers or identifiers.")
        row = re.split(r"[,;\s]+", line)
        width = width or len(row)
        if len(row) != width:
            raise ValueError("Inconsistent row widths. Check for missing samples.")
        if kind == "ECG" and width not in (PRE + POST, PRE + POST + 2):
            raise ValueError("Each beat must be one row of 200 or 202 values.")
        if kind == "EEG" and values and width != 1:
            raise ValueError("Supply one channel in a single row or column.")
        try:
            values.extend(map(float, row))
        except ValueError:
            raise ValueError("Invalid signal number.") from None
    if not values:
        raise ValueError("Empty signal.")
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite signal values.")
    return values if kind == "EEG" else values.reshape(-1, width)


def _beat_preview_reason(data, complete):
    """Verify necessary timing and waveform conditions for one filtered recording."""
    width = PRE + POST
    if data.shape[1] == width:
        return "Missing measured R–R intervals. No default intervals are substituted."
    rr = data[:, -2:]
    if np.any((rr < 1) | (rr > 2**24) | (rr != np.floor(rr))):
        raise ValueError("R–R intervals must be positive whole samples representable in float32.")
    if not np.array_equal(rr[:-1, 1], rr[1:, 0]):
        return "R–R continuity cannot be established. Check gaps, row order and recording changes."
    # For adjacent R positions less than one window apart, the overlapping
    # samples must have come from the same full-record filter output.
    for i in np.flatnonzero(rr[:-1, 1] < width):
        shift = int(rr[i, 1])
        if not np.array_equal(data[i, shift:width].astype(np.float32),
                              data[i + 1, :width-shift].astype(np.float32)):
            return "Overlapping beat samples disagree. Check R–R units and full-record filtering."
    if len(data) < 11 or complete is not True:
        return "Scoring requires one complete recording and at least 11 consecutive beats."
    return ""


def uploaded_record(kind, text, *, fs, channel, unit, complete=False):
    """Validate declared metadata and structure. Acquisition cannot be inferred from text."""
    spec = CONTRACTS[kind]
    if (fs, channel, unit) != (spec.fs, spec.channel, spec.unit):
        raise ValueError(f"Expected {spec.channel} at {spec.fs} Hz in {spec.unit}.")
    data = _numeric_rows(text, kind)
    if kind == "EEG":
        check_uploaded_waveforms(data)
        tail = len(data) % SEGMENT_LEN
        if tail and len(data) != 4097:
            raise ValueError("Expected whole 178-sample windows or one 4,097-sample Bonn trace.")
        rows = data[:len(data) - tail].reshape(-1, SEGMENT_LEN)
        check_uploaded_waveforms(rows)
        return Recording(kind, rows, "upload", tail=tail)

    # Match the WFDB loader's float32 representation, including rounding.
    check_uploaded_waveforms(data[:, :PRE + POST])
    reason = _beat_preview_reason(data, complete)
    data = data.astype(np.float32)
    check_uploaded_waveforms(data[:, :PRE + POST])
    return Recording(kind, data, "upload", preview_reason=reason)


def local_ecg(root, record):
    """Read one complete DS2 recording through the production loader without writing a cache."""
    if record not in DS2:
        raise ValueError("Choose a DS2 record.")
    ds = MITBIHDataset(root=root, records=[record], use_cache=False)
    rows, labels, meta = ds.load_with_metadata()
    if not len(rows) or not np.all(meta.record_ids == record):
        raise ValueError("Missing or mixed record context.")
    return Recording("ECG", rows, record), labels


def dispersion(scores):
    """Return top-two score gap and Shannon entropy divided by log(class count)."""
    scores = validate_proba(scores)
    if scores.shape[1] < 2:
        raise ValueError("Expected at least two classes.")
    ranked = np.sort(scores, axis=1)
    return ranked[:, -1] - ranked[:, -2], entr(scores).sum(axis=1) / np.log(scores.shape[1])


def score_record(bundle, recording):
    """Transform the complete context once. Keep the estimator's actual decision rule."""
    spec = CONTRACTS[recording.kind]
    x = recording.rows
    if recording.preview_reason:
        raise ValueError(recording.preview_reason)
    if (bundle["experiment"] != spec.experiment or x.ndim != 2 or not len(x)
            or x.shape[1] != spec.width or not np.isfinite(x).all()):
        raise ValueError("Input and model are incompatible.")
    check_uploaded_waveforms(x if recording.kind == "EEG" else x[:, :PRE + POST])
    groups = np.repeat(recording.record, len(x))
    features = bundle["features"].transform(x, groups)
    if features.shape != (len(x), spec.features) or not np.isfinite(features).all():
        raise ValueError("Invalid extracted features. Check the signal scale and variation.")
    model = bundle["model"]
    scores = model_proba(model, features, np.arange(len(spec.classes)))
    decisions = np.asarray(model.predict(features))
    if decisions.shape != (len(x),) or not np.isin(decisions, np.arange(len(spec.classes))).all():
        raise ValueError("Unexpected decision labels.")
    return scores, decisions


def synthetic_signal(kind, seconds=12):
    """Deterministic illustrative traces for exercising the UI, without clinical labels."""
    rng = np.random.default_rng(42)
    if kind == "EEG":
        t = np.arange(EEGStream.fs * seconds) / EEGStream.fs
        phase = np.arange(len(COMMON_18_CHANNELS))[:, None] * .18
        return 20 * np.sin(2 * np.pi * 9 * t + phase) + rng.normal(0, 4, (len(phase), len(t)))
    if kind != "ECG":
        raise ValueError("Unknown modality.")
    t = np.arange(FS * seconds) / FS
    x = .025 * np.sin(2 * np.pi * .4 * t) + rng.normal(0, .005, len(t))
    for peak in np.arange(.6, seconds, .8):
        for lag, amp, spread in ((-.16, .11, .025), (-.025, -.16, .009), (0, 1., .012),
                                 (.027, -.25, .011), (.22, .26, .055)):
            x += amp * np.exp(-.5 * ((t - peak - lag) / spread)**2)
    return x[None, :]


def example(kind):
    """One offline synthetic example per input schema."""
    if kind == "EEG":
        t = np.arange(12 * SEGMENT_LEN) / SAMPLING_RATE
        rng = np.random.default_rng(18)
        wave = (35 * np.sin(2 * np.pi * 9 * t) + 22 * np.sin(2 * np.pi * 3 * t)
                + rng.normal(0, 10, len(t))) * (1 + 4 * np.exp(-((t - 6) / 1.6)**2))
        return Recording(kind, wave.reshape(-1, SEGMENT_LEN), "synthetic")
    wave = _bandpass(synthetic_signal(kind)[0])
    peaks = np.arange(216, len(wave), 288)
    rows = [np.r_[wave[p-PRE:p+POST], p-left, right-p]
            for left, p, right in zip(peaks, peaks[1:], peaks[2:])]
    return Recording(kind, np.array(rows, dtype=np.float32), "synthetic")


def replay(kind, seconds, block=64):
    """Rebuild only a synthetic prefix. Report availability and actual delivery separately."""
    if kind not in CONTRACTS or not 1 <= seconds <= 12 or block < 1:
        raise ValueError("Invalid replay request.")
    stream = (EEGStream("demo", fs=256, channels=COMMON_18_CHANNELS, unit="uV")
              if kind == "EEG" else ECGStream("demo", fs=FS, lead="MLII", unit="mV"))
    x = synthetic_signal(kind)[:, :seconds * stream.fs]
    events = []
    for start in range(0, x.shape[1], block):
        chunk = x[:, start:start + block]
        for frame in stream.push("demo", start, chunk):
            events.append((frame, start + chunk.shape[1]))
    return x[0], stream.fs, events
