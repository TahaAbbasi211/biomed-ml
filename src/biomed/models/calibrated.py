"""Group-aware probability calibration and calibration metrics."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ..evaluation._split import fit_model


def _clip_proba(proba, eps=1e-7):
    p = np.asarray(proba, dtype=float)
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


def expected_calibration_error(y_true, proba, n_bins=10, class_index=None):
    """Compute Expected Calibration Error (overall top-label or per-class OvR)."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(proba, dtype=float)
    if class_index is not None:
        conf = p_arr[:, int(class_index)]
        acc = (y_arr == int(class_index)).astype(float)
    else:
        conf = p_arr.max(axis=1)
        acc = (p_arr.argmax(axis=1) == y_arr).astype(float)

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
    p_arr = np.asarray(proba, dtype=float)
    if labels is None:
        labels = np.arange(p_arr.shape[1])
    one_hot = np.zeros_like(p_arr, dtype=float)
    for col, cls in enumerate(labels):
        one_hot[y_arr == cls, col] = 1.0
    return float(np.mean(np.sum((p_arr - one_hot) ** 2, axis=1)))


class GroupAwareCalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Calibrates a classifier using group-aware internal out-of-fold predictions.

    Supports ``method='temperature'`` (single scalar temperature on log-probs),
    ``method='sigmoid'`` (one-vs-rest Platt scaling on log-odds, normalized),
    or ``method='isotonic'`` (one-vs-rest isotonic calibration, normalized).
    When ``groups`` is passed to ``fit(..., groups=...)``, internal folds use
    ``StratifiedGroupKFold`` so all samples of a patient/recording stay together.
    """

    accepts_groups = True

    def __init__(self, base=None, method="temperature", n_splits=3,
                 random_state=42, ensemble=False):
        self.base = base
        self.method = method
        self.n_splits = n_splits
        self.random_state = random_state
        self.ensemble = ensemble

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

    def _calibrate_proba(self, raw_proba):
        p = _clip_proba(raw_proba)
        if self.method == "temperature":
            return apply_temperature_scaling(p, self.temperature_)
        n_classes = len(self.classes_)
        out = np.zeros_like(p, dtype=float)
        if self.method == "sigmoid":
            logits = np.log(p)
            for k in range(n_classes):
                cal = self.calibrators_[k]
                out[:, k] = p[:, k] if cal is None else cal.predict_proba(logits[:, [k]])[:, 1]
        else:
            for k in range(n_classes):
                cal = self.calibrators_[k]
                out[:, k] = p[:, k] if cal is None else cal.predict(p[:, k])
        row_sums = out.sum(axis=1, keepdims=True)
        safe = np.where(row_sums <= 0.0, 1.0, row_sums)
        out = out / safe
        zero_rows = (row_sums[:, 0] <= 0.0)
        if zero_rows.any():
            out[zero_rows] = 1.0 / n_classes
        return out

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
        n_classes = len(self.classes_)
        n = len(y_arr)
        g_arr = None if groups is None else np.asarray(groups)

        if g_arr is not None:
            n_groups = len(np.unique(g_arr))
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
        for tr, te in splits:
            if g_arr is not None:
                assert set(g_arr[tr]).isdisjoint(g_arr[te]), "group leakage in calibration!"
            est = clone(self.base)
            g_tr = None if g_arr is None else g_arr[tr]
            fit_model(est, X[tr], y_arr[tr], g_tr)
            p_te = est.predict_proba(X[te])
            for j, cls in enumerate(est.classes_):
                col = int(np.where(self.classes_ == cls)[0][0])
                oof[te, col] = p_te[:, j]
            if self.ensemble:
                fold_models.append(est)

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

    def predict_proba(self, X):
        if self.ensemble and self.fold_models_:
            probs = []
            for est in self.fold_models_:
                full = np.zeros((len(X), len(self.classes_)), dtype=float)
                p = est.predict_proba(X)
                for j, cls in enumerate(est.classes_):
                    col = int(np.where(self.classes_ == cls)[0][0])
                    full[:, col] = p[:, j]
                probs.append(self._calibrate_proba(full))
            return np.mean(probs, axis=0)

        p = self.estimator_.predict_proba(X)
        full = np.zeros((len(X), len(self.classes_)), dtype=float)
        for j, cls in enumerate(self.estimator_.classes_):
            col = int(np.where(self.classes_ == cls)[0][0])
            full[:, col] = p[:, j]
        return self._calibrate_proba(full)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
