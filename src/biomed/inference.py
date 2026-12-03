import re

import joblib
import numpy as np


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


def predict_proba(bundle, segments, class_index=None):
    """Class probability matrix (n_samples, n_classes) for each segment.

    If class_index is given, returns the 1D array for that class column.
    """
    feats = bundle["features"].transform(segments)
    proba = bundle["model"].predict_proba(feats)
    if class_index is not None:
        return proba[:, class_index]
    return proba


def predict_positive_proba(bundle, segments):
    """Model score of the positive class (column 1) for binary classifiers."""
    return predict_proba(bundle, segments, class_index=1)
