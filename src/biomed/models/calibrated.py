"""Group-aware probability calibration and calibration metrics."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ..evaluation._split import fit_model, validate_groups
from ..evaluation.probabilities import (model_proba, positive_proba, validate_proba,
                                        class_order)


def _clip_proba(proba, eps=1e-7):
    p = validate_proba(proba)
    p = np.clip(p, eps, 1.0 - eps)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature_scaling(proba, y_idx):
    """Find scalar temperature T > 0 minimizing multiclass NLL on log-probs."""
    p = _clip_proba(proba)
    logits = np.log(p)
    labels = np.arange(p.shape[1])

    def _loss(log_t):
        scaled = logits / np.exp(log_t)
        scaled -= scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True)
        return float(log_loss(y_idx, probs, labels=labels))

    res = minimize_scalar(_loss, bounds=(np.log(0.1), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature_scaling(proba, temperature):
    """Apply scalar temperature scaling to a probability matrix."""
    p = _clip_proba(proba)
    logits = np.log(p) / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)


def expected_calibration_error(y_true, proba, n_bins=10, class_index=None, labels=None):
    """Top-label ECE or one-vs-rest ECE for a zero-based column index.

    labels gives the class identity of each column, defaulting to 0 through K-1.
    """
    if (isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer))
            or n_bins < 1):
        raise ValueError("n_bins must be a positive integer")
    y_arr = np.asarray(y_true, dtype=object)
    if y_arr.ndim != 1 or not len(y_arr):
        raise ValueError("Expected a nonempty one-dimensional target vector")
    p_arr = validate_proba(proba, len(y_arr))
    classes = np.arange(p_arr.shape[1]) if labels is None else class_order(labels)
    if len(classes) != p_arr.shape[1]:
        raise ValueError("Expected one label per probability column")
    if not set(y_arr).issubset(classes):
        raise ValueError("Unknown target labels for ECE")
    if class_index is not None:
        if (isinstance(class_index, (bool, np.bool_))
                or not isinstance(class_index, (int, np.integer))
                or not 0 <= class_index < len(classes)):
            raise ValueError("class_index must identify a probability column")
        conf = p_arr[:, class_index]
        acc = y_arr == classes[class_index]
    else:
        conf = p_arr.max(axis=1)
        acc = classes[p_arr.argmax(axis=1)] == y_arr

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = len(y_arr)
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        if i == int(n_bins) - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if mask.any():
            ece += (mask.sum() / float(n)) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def brier_score_multiclass(y_true, proba, labels=None):
    """Compute multiclass Brier score: mean squared error over class indicators."""
    y_arr = np.asarray(y_true)
    p_arr = validate_proba(proba, len(y_arr))
    if labels is None:
        labels = np.arange(p_arr.shape[1])
    labels = class_order(labels)
    if len(labels) != p_arr.shape[1] or not set(y_arr).issubset(labels):
        raise ValueError("Invalid Brier score labels")
    one_hot = np.zeros_like(p_arr, dtype=float)
    for col, cls in enumerate(labels):
        one_hot[y_arr == cls, col] = 1.0
    return float(np.mean(np.sum((p_arr - one_hot) ** 2, axis=1)))


class _CalibrationMethods:
    def _fit_calibrator(self, oof_proba, y_idx):
        n_classes = len(self.classes_)
        if self.method == "temperature":
            self.temperature_ = fit_temperature_scaling(oof_proba, y_idx)
            self.calibrators_ = None
            return
        if self.method == "sigmoid":
            logits = np.log(_clip_proba(oof_proba))
            cals = []
            for k in range(n_classes):
                y_bin = (y_idx == k).astype(int)
                if len(np.unique(y_bin)) < 2:
                    cals.append(None)
                else:
                    lr = LogisticRegression(C=1e6, max_iter=1000)
                    lr.fit(logits[:, [k]], y_bin)
                    cals.append(lr)
            self.calibrators_ = cals
            return
        if self.method == "isotonic":
            p = _clip_proba(oof_proba)
            cals = []
            for k in range(n_classes):
                y_bin = (y_idx == k).astype(float)
                if len(np.unique(y_bin)) < 2:
                    cals.append(None)
                else:
                    iso = IsotonicRegression(out_of_bounds="clip")
                    iso.fit(p[:, k], y_bin)
                    cals.append(iso)
            self.calibrators_ = cals
            return
        raise ValueError(
            f"Unknown calibration method '{self.method}'. "
            "Use 'temperature', 'sigmoid', or 'isotonic'."
        )

    def _calibrate_proba(self, raw_proba, present=None):
        """Mask unobserved classes before normalizing any one-vs-rest scores."""
        p = _clip_proba(raw_proba)
        n_classes = len(self.classes_)
        out = np.zeros_like(p, dtype=float)
        if self.method == "temperature":
            out = apply_temperature_scaling(p, self.temperature_)
            if present is None or present.all():
                return out
        elif self.method == "sigmoid":
            logits = np.log(p)
            for k in range(n_classes):
                cal = self.calibrators_[k]
                out[:, k] = p[:, k] if cal is None else positive_proba(cal, logits[:, [k]])
        else:
            for k in range(n_classes):
                cal = self.calibrators_[k]
                out[:, k] = p[:, k] if cal is None else cal.predict(p[:, k])
        if present is None:
            present = np.ones(n_classes, dtype=bool)
        out[:, ~present] = 0.
        empty = out.sum(axis=1) == 0
        if empty.any():
            # Use the validated original distribution, before logarithmic clipping.
            fallback = np.asarray(raw_proba)[empty] * present
            fallback[fallback.sum(axis=1) == 0] = present
            out[empty] = fallback
        return out / out.sum(axis=1, keepdims=True)


class CalibrationMap(_CalibrationMethods):
    """Learn a probability mapping from out-of-sample scores on training rows.

    The fitted map itself is a training artifact. Its training rows cannot
    estimate calibration performance. Targets are zero-based column indices.
    """

    def __init__(self, method="temperature"):
        self.method = method

    def fit(self, proba, y):
        y = np.asarray(y)
        p = validate_proba(proba, len(y))
        self.classes_ = np.arange(p.shape[1])
        if not len(y) or not np.isin(y, self.classes_).all():
            raise ValueError("Invalid calibration targets")
        self.present_ = np.isin(self.classes_, y)
        self._fit_calibrator(p, y)
        return self

    def transform(self, proba):
        """Keep absent classes at zero. If all observed scores vanish, use
        restricted raw probabilities, then uniform mass on observed classes
        only if the raw distribution also has no support there.
        """
        p = validate_proba(proba, n_classes=len(self.classes_))
        out = self._calibrate_proba(p, self.present_)
        return validate_proba(out, len(p), len(self.classes_))

    def parameters(self):
        """Return aggregate fit diagnostics without serializing observation data."""
        if self.method == "temperature":
            return {"temperature": self.temperature_}
        if self.method == "sigmoid":
            return {"coefficients": [None if m is None else
                                     [float(m.coef_[0, 0]), float(m.intercept_[0])]
                                     for m in self.calibrators_]}
        return {"knots": [0 if m is None else len(m.X_thresholds_) for m in self.calibrators_]}


class GroupAwareCalibratedClassifier(ClassifierMixin, BaseEstimator, _CalibrationMethods):
    """Calibrates a classifier using group-aware internal out-of-fold predictions.

    Supports ``method='temperature'`` (single scalar temperature on log-probs),
    ``method='sigmoid'`` (one-vs-rest Platt scaling on log probabilities, normalized),
    or ``method='isotonic'`` (one-vs-rest isotonic calibration, normalized).
    When ``groups`` is passed to ``fit(..., groups=...)``, internal folds use
    ``StratifiedGroupKFold`` so all samples of a patient/recording stay together.
    """

    accepts_groups = True
    internal_validation = True

    def __init__(self, base=None, method="temperature", n_splits=3,
                 random_state=42, ensemble=False):
        self.base = base
        self.method = method
        self.n_splits = n_splits
        self.random_state = random_state
        self.ensemble = ensemble

    def fit(self, X, y, groups=None):
        if self.method not in ("temperature", "sigmoid", "isotonic"):
            raise ValueError(
                f"Unknown calibration method '{self.method}'. "
                "Use 'temperature', 'sigmoid', or 'isotonic'."
            )
        n_splits = int(self.n_splits)
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {self.n_splits}.")

        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        if len(y_arr) != len(X):
            raise ValueError("Data and target length mismatch")
        n_classes = len(self.classes_)
        n = len(y_arr)
        g_arr = None if groups is None else validate_groups(groups, n)

        if g_arr is not None:
            n_groups = len(np.unique(g_arr))
            if n_groups < 2:
                raise ValueError("Calibration requires at least two groups")
            k = min(n_splits, n_groups)
            splitter = StratifiedGroupKFold(
                n_splits=max(2, k), shuffle=True, random_state=self.random_state
            )
            splits = list(splitter.split(np.zeros(n), y_idx, g_arr))
        else:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.random_state
            )
            splits = list(splitter.split(np.zeros(n), y_idx))

        oof = np.zeros((n, n_classes), dtype=float)
        fold_models = []
        self.split_audit_ = []
        coverage = np.zeros(n, dtype=int)
        for tr, te in splits:
            if g_arr is not None:
                if not set(g_arr[tr]).isdisjoint(g_arr[te]):
                    raise ValueError("Group leakage in calibration")
                self.split_audit_.append({"train_subjects": np.unique(g_arr[tr]).tolist(),
                                          "validation_subjects": np.unique(g_arr[te]).tolist()})
            est = clone(self.base)
            g_tr = None if g_arr is None else g_arr[tr]
            fit_model(est, X[tr], y_arr[tr], g_tr)
            oof[te] = self._raw(est, X[te])
            coverage[te] += 1
            if self.ensemble:
                fold_models.append(est)

        if not np.all(coverage == 1):
            raise ValueError("Incomplete OOF calibration coverage")
        self._fit_calibrator(oof, y_idx)
        if self.ensemble:
            self.fold_models_ = fold_models
            self.estimator_ = None
        else:
            est_full = clone(self.base)
            fit_model(est_full, X, y_arr, g_arr)
            self.estimator_ = est_full
            self.fold_models_ = None
        return self

    def _raw(self, est, X):
        # A weighted base can expose a wider vocabulary than the fitted
        # calibrator. Use its unweighted probabilities and observed labels.
        from .weighted import WeightedDecisionClassifier
        from sklearn.pipeline import Pipeline
        while isinstance(est, Pipeline):
            for _, step in est.steps[:-1]:
                if step is not None and step != "passthrough":
                    X = step.transform(X)
            est = est.steps[-1][1]
        if isinstance(est, WeightedDecisionClassifier):
            return self._raw(est.base, X)
        return model_proba(est, X, self.classes_)

    def predict_proba(self, X):
        estimators = self.fold_models_ if self.ensemble else [self.estimator_]
        p = np.mean([self._calibrate_proba(self._raw(est, X)) for est in estimators], axis=0)
        return validate_proba(p, len(X), len(self.classes_))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
