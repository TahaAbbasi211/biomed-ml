import re

import joblib
import numpy as np

from .evaluation.probabilities import model_proba, positive_proba


def load_bundle(path):
    return joblib.load(path)


def parse_signal(text):
    """Parse numbers separated by spaces, commas, semicolons or newlines."""
    tokens = [t for t in re.split(r"[,\s;]+", text.strip()) if t]
    try:
        return np.array([float(t) for t in tokens])
    except ValueError as e:
        raise ValueError(
            "The file must contain only numbers separated by spaces, "
            "commas or newlines."
        ) from e


def split_segments(values, segment_len=178):
    """Cut a long signal into non-overlapping segments; drop the remainder."""
    n = len(values) // segment_len
    if n == 0:
        raise ValueError(
            f"Need at least {segment_len} values, got {len(values)}."
        )
    return values[: n * segment_len].reshape(n, segment_len)


def parse_ecg_beats(text, beat_len=200, prev_rr=288.0, next_rr=288.0):
    """Parse uploaded ECG beats as (n_beats, beat_len + 2) float arrays.

    Accepts rows of beat_len waveform samples (appending prev_rr, next_rr),
    rows of beat_len + 2 values (waveform + pre/post R-R intervals in samples),
    or a single flattened beat of beat_len or beat_len + 2 values.
    """
    if (
        not np.isfinite(prev_rr)
        or not np.isfinite(next_rr)
        or prev_rr <= 0
        or next_rr <= 0
    ):
        raise ValueError("Pre and post R-R intervals must be positive numbers.")

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(
            f"Expected {beat_len}-sample beat waveform(s) or "
            f"{beat_len + 2}-value row(s) (waveform + pre/post R-R), got empty input."
        )

    rows = []
    for line in lines:
        tokens = [t for t in re.split(r"[,\s;]+", line) if t]
        try:
            rows.append([float(t) for t in tokens])
        except ValueError as e:
            raise ValueError(
                "The file must contain only numbers separated by spaces, "
                "commas, semicolons or newlines."
            ) from e

    lengths = {len(r) for r in rows}
    if lengths == {beat_len + 2}:
        arr = np.asarray(rows, dtype=float)
    elif lengths == {beat_len}:
        beats = np.asarray(rows, dtype=float)
        rr = np.tile([float(prev_rr), float(next_rr)], (len(beats), 1))
        arr = np.hstack([beats, rr])
    else:
        flat = [v for r in rows for v in r]
        if len(flat) == beat_len + 2:
            arr = np.asarray(flat, dtype=float).reshape(1, beat_len + 2)
        elif len(flat) == beat_len:
            beats = np.asarray(flat, dtype=float).reshape(1, beat_len)
            rr = np.array([[float(prev_rr), float(next_rr)]], dtype=float)
            arr = np.hstack([beats, rr])
        else:
            raise ValueError(
                f"Expected {beat_len}-sample beat waveform(s) or "
                f"{beat_len + 2}-value row(s) (waveform + pre/post R-R), "
                f"got row lengths {sorted(lengths)} ({len(flat)} total values)."
            )

    if not np.isfinite(arr).all():
        raise ValueError("Signal values must be finite numbers.")
    if (arr[:, beat_len:] <= 0).any():
        raise ValueError(
            "Pre and post R-R intervals in the last two columns must be positive."
        )
    return arr


def predict_proba(bundle, segments, class_index=None, groups=None):
    """Class probability matrix (n_samples, n_classes) for each segment.

    If class_index is given, returns the 1D array for that class column.
    """
    feats = bundle["features"].transform(segments, groups)
    proba = model_proba(bundle["model"], feats, bundle.get("labels"))
    if class_index is not None:
        return proba[:, class_index]
    return proba


def predict_classes(bundle, segments, groups=None):
    """Predicted class labels for each segment using the bundle's decision rule."""
    feats = bundle["features"].transform(segments, groups)
    return np.asarray(bundle["model"].predict(feats))


def predict_positive_proba(bundle, segments):
    """Model score of the positive class (label 1) for binary classifiers."""
    return positive_proba(bundle["model"], bundle["features"].transform(segments))
