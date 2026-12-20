"""Online research adapter for a frozen causal EEG classifier."""
from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from .evaluation._split import fit_model, validate_groups
from .evaluation.probabilities import positive_proba
from .models.sklearn_models import build_model
from .streaming import EEGStream, Frame


@dataclass(frozen=True)
class Decision:
    record: str
    available_at: int
    score: float
    notification: bool
    warning: bool
    warmup: bool


class EEGDetector:
    """Train only on allowed causal frames, then consume raw samples in order.

    Provide subject IDs from the training partition. Thresholds must have
    been frozen independently of the incoming stream. A reset discards
    all signal and alarm state while preserving the fitted model.
    """

    def __init__(self, frames, labels, subjects, *, threshold):
        frames = list(frames)
        if not frames or any(not isinstance(f, Frame) or f.schema != EEGStream.schema
                             or f.features.shape != (52,) for f in frames):
            raise ValueError("Expected causal EEG frames, not offline matrices or bundles")
        y = np.asarray(labels)
        groups = validate_groups(subjects, len(frames))
        if (y.shape != (len(frames),) or groups.shape != y.shape
                or not np.isin(y, [-1, 0, 1]).all() or not 0 < threshold <= 1):
            raise ValueError("Invalid training labels, subjects or threshold")
        mask = y >= 0
        identities = {}
        seen = set()
        for frame, subject in zip(frames, groups):
            key = (frame.record, frame.anchor)
            if (identities.setdefault(frame.record, subject) != subject or key in seen
                    or frame.available_at - frame.anchor != EEGStream.width):
                raise ValueError("Inconsistent training frame identity or clock")
            seen.add(key)
        if set(y[mask]) != {0, 1}:
            raise ValueError("Training requires both classes")
        self._threshold = float(threshold)
        x = np.stack([f.features for f in frames])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            self._model = fit_model(build_model("logreg"), x[mask], y[mask], groups[mask])
        self._stream = None

    def reset(self, record, *, fs, channels, unit, start=0):
        """Begin a new contiguous recording or restart after a known gap."""
        stream = EEGStream(record, fs=fs, channels=channels, unit=unit)
        stream.reset(record, start)
        self._stream = stream
        self._run = 0

    def push(self, record, start, samples):
        """Emit decisions at completed window ends without waiting for the next window."""
        if self._stream is None:
            raise ValueError("Reset with the incoming source metadata first")
        decisions = []
        for frame in self._stream.push(record, start, samples):
            score = float(positive_proba(self._model, frame.features[None, :])[0])
            self._run = self._run + 1 if score >= self._threshold else 0
            decisions.append(Decision(record, frame.available_at, score, self._run == 2,
                                      self._run >= 2, frame.warmup))
        return decisions
