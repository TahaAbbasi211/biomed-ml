from abc import ABC, abstractmethod


class BaseFeatureExtractor(ABC):
    """Turns a 2D array (n_samples, n_points) into a 2D feature array."""

    is_stateful = False

    @property
    @abstractmethod
    def feature_names(self):
        raise NotImplementedError

    def fit(self, X, y=None, groups=None):
        """Fit any training-fold state (no-op for stateless extractors)."""
        return self

    @abstractmethod
    def transform(self, X, groups=None):
        raise NotImplementedError

    def fit_transform(self, X, y=None, groups=None):
        """Fit on X (and optional y/groups) and return transformed features."""
        return self.fit(X, y, groups).transform(X, groups)
