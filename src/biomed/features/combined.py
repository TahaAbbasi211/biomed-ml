import numpy as np

from ..data import SignalBatch
from .base import BaseFeatureExtractor


def _merge_outputs(extractors, parts):
    batches = [p for p in parts if isinstance(p, SignalBatch)]
    if not batches:
        return np.hstack(parts)

    signals = np.concatenate([b.signals for b in batches], axis=1)
    sig_names = []
    for b in batches:
        sig_names.extend(b.signal_names)

    aux_parts = []
    aux_names = []
    for ext, part in zip(extractors, parts):
        if isinstance(part, SignalBatch):
            if part.aux is not None:
                aux_parts.append(part.aux)
                aux_names.extend(part.aux_names)
        else:
            arr = np.asarray(part, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
            aux_parts.append(arr)
            names = getattr(ext, "feature_names", None)
            if names and len(names) == arr.shape[1]:
                aux_names.extend(names)
            else:
                aux_names.extend(
                    f"aux_{len(aux_names) + i}" for i in range(arr.shape[1])
                )

    aux = np.hstack(aux_parts) if aux_parts else None
    return SignalBatch(
        signals,
        aux=aux,
        signal_names=sig_names,
        aux_names=aux_names if aux is not None else None,
    )


class CombinedFeatures(BaseFeatureExtractor):
    """Runs several extractors and stacks their features side by side."""

    def __init__(self, extractors):
        self.extractors = list(extractors)

    @property
    def is_stateful(self):
        return any(getattr(e, "is_stateful", False) for e in self.extractors)

    @property
    def feature_names(self):
        names = []
        for e in self.extractors:
            names += e.feature_names
        return names

    def fit(self, X, y=None, groups=None):
        for e in self.extractors:
            e.fit(X, y, groups)
        return self

    def transform(self, X, groups=None):
        parts = [e.transform(X, groups) for e in self.extractors]
        return _merge_outputs(self.extractors, parts)

    def fit_transform(self, X, y=None, groups=None):
        parts = [e.fit_transform(X, y, groups) for e in self.extractors]
        return _merge_outputs(self.extractors, parts)
