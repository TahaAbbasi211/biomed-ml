import numpy as np

from .base import BaseFeatureExtractor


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
        return np.hstack([e.transform(X, groups) for e in self.extractors])

    def fit_transform(self, X, y=None, groups=None):
        return np.hstack([e.fit_transform(X, y, groups) for e in self.extractors])
