"""Decision weighting leaves the estimator's probabilities unchanged."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from ..evaluation._split import fit_model, group_parameter, internal_validation
from ..evaluation.probabilities import class_order, model_proba, validate_proba


class UnsupportedDecisionError(ValueError):
    """At least one sample has no positive probability on an eligible class."""


def weighted_decision_indices(proba, weights):
    """Return column indices, breaking positive ties in column order.

    An unsupported row invalidates the entire decision rule for this population.
    Never substitute a suppressed class or drop individual evaluation rows.
    """
    p = validate_proba(proba)
    w = np.asarray(weights, dtype=float)
    if w.shape != (p.shape[1],) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Expected a finite nonnegative weight per probability column")
    scores = p * w
    unsupported = np.count_nonzero(~(scores > 0).any(axis=1))
    if unsupported:
        raise UnsupportedDecisionError(
            f"No positive eligible weighted score for {unsupported} of {len(p)} rows")
    return scores.argmax(axis=1)


class WeightedDecisionClassifier(ClassifierMixin, BaseEstimator):
    """Weights follow labels, defaulting to integer labels 0 through K-1.

    classes_ describes the expanded probability matrix. A zero weight
    suppresses a decision, without suppressing the corresponding probability.
    """

    def __init__(self, base=None, weights=None, labels=None):
        self.base = base
        self.weights = weights
        self.labels = labels

    def __setstate__(self, state):
        super().__setstate__(state)
        if "labels" not in state:
            self.labels = None
            if hasattr(self, "classes_"):
                self.classes_ = np.arange(len(self.weights))

    @property
    def output_labels(self):
        return class_order(np.arange(len(self.weights)) if self.labels is None else self.labels)

    @property
    def accepts_groups(self):
        return group_parameter(self.base) is not None

    @property
    def internal_validation(self):
        return internal_validation(self.base)

    def fit(self, X, y, groups=None, **fit_params):
        labels = self.output_labels
        w = np.asarray(self.weights, dtype=float)
        if w.shape != labels.shape or not np.isfinite(w).all() or (w < 0).any() or not w.any():
            raise ValueError("Expected a finite nonnegative weight per class and a positive weight")
        if not set(y).issubset(labels):
            raise ValueError("Unknown training labels for decision weights")
        fit_model(self.base, X, y, groups, **fit_params)
        self.classes_ = labels.copy()
        return self

    def predict_proba(self, X):
        return model_proba(self.base, X, self.classes_)

    def decision_scores(self, X):
        """Unnormalized scores for the decision rule only."""
        return self.predict_proba(X) * np.asarray(self.weights, dtype=float)

    def predict(self, X):
        return self.classes_[weighted_decision_indices(self.predict_proba(X), self.weights)]
