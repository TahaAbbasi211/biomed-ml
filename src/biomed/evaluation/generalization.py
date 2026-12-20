"""Part 5 development-only comparisons. Never feed descriptive shift estimates into fitting."""
from collections import deque

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import log_loss

from ..models.calibrated import expected_calibration_error
from ..models.sklearn_models import build_model
from .probabilities import validate_proba


def fixed_tree(*, binary):
    """No internal validation or outcome-dependent tuning."""
    return build_model("hist_gb", dict(max_iter=40 if binary else 50, max_leaf_nodes=15,
                                       early_stopping=False, random_state=42,
                                       class_weight="balanced" if binary else None))


class PastMedian:
    """One bounded history per uninterrupted recording, updated after each comparison."""
    def __init__(self, length):
        if type(length) is not int or length < 1:
            raise ValueError("Expected a positive history length")
        self.history = deque(maxlen=length)

    def update(self, row):
        row = np.asarray(row, dtype=float)
        if (row.ndim != 1 or not row.size or not np.isfinite(row).all()
                or (self.history and self.history[0].shape != row.shape)):
            raise ValueError("Inconsistent history input")
        previous = np.median(self.history, axis=0) if self.history else None
        self.history.append(row.copy())
        return previous


def shift(train, held, names):
    """Mean absolute decile differences divided by training IQR, feature by feature."""
    a, b = np.asarray(train), np.asarray(held)
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or len(names) != a.shape[1]
            or len(set(names)) != len(names) or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected aligned finite features and distinct names")
    info = {"train_rows": len(a), "test_rows": len(b)}
    if not len(a) or not len(b):
        return {**info, "distance": None, "excluded": None, "by_feature": {}}
    quantiles = np.arange(1, 10) / 10
    iqr = np.diff(np.quantile(a, [.25, .75], axis=0), axis=0)[0]
    valid = iqr > 1e-12
    gap = abs(np.quantile(b, quantiles, axis=0) - np.quantile(a, quantiles, axis=0))
    values = gap.mean(axis=0)[valid] / iqr[valid]
    return {**info, "distance": float(values.mean()) if len(values) else None,
            "excluded": int((~valid).sum()),
            "by_feature": dict(zip(np.asarray(names)[valid].tolist(), values.tolist()))}


def describe(values):
    """Equal-subject summaries with explicit undefined support."""
    x = [v for v in values if v is not None]
    return {"subjects": len(x), "median": float(np.median(x)) if x else None,
            "mean": float(np.mean(x)) if x else None,
            "range": [float(min(x)), float(max(x))] if x else None}


def shift_summary(patients):
    result = {}
    for key in next(iter(patients.values())):
        strata = [p[key] for p in patients.values()]
        names = sorted({name for row in strata for name in row["by_feature"]})
        result[key] = {
            "distance": describe(r["distance"] for r in strata),
            "excluded": describe(r["excluded"] for r in strata),
            "features": {name: describe(r["by_feature"].get(name) for r in strata)
                         for name in names},
        }
    return result


def association(distance, outcome):
    """Exploratory rank coefficient. No window-wise significance test."""
    if set(distance) != set(outcome):
        raise ValueError("Mismatched subjects")
    pairs = [(value, outcome[s]) for s, value in distance.items()
             if value is not None and outcome[s] is not None]
    rho = None
    if len(pairs) > 2:
        a, b = zip(*pairs)
        if len(set(a)) > 1 and len(set(b)) > 1:
            rho = float(spearmanr(a, b).statistic)
    return {"subjects": len(pairs), "spearman": rho}


def calibration(y, probabilities):
    """Binary positive-class or multiclass summed Brier. ECE uses ten equal-width bins."""
    p = validate_proba(probabilities, n_rows=len(y))
    classes = np.arange(p.shape[1])
    y = np.asarray(y)
    if not len(y):
        return None
    if y.ndim != 1 or not np.isin(y, classes).all():
        raise ValueError("Unexpected targets")
    binary = len(classes) == 2
    loss = (p[:, 1] - y) ** 2 if binary else ((p - (y[:, None] == classes)) ** 2).sum(axis=1)
    return {"rows": len(y), "brier": float(loss.mean()),
            "log_loss": float(log_loss(y, p, labels=classes)),
            "ece": expected_calibration_error(y, p, class_index=1 if binary else None)}


def paired_change(before, after, draws=2000):
    """Patient-weighted difference, using only patients defined under both arms."""
    if set(before) != set(after) or not before:
        raise ValueError("Expected identical nonempty subject sets")
    delta = np.array([after[s] - before[s] if after[s] is not None and before[s] is not None
                      else np.nan for s in sorted(before)])
    sampled = np.random.default_rng(42).choice(delta, size=(draws, len(delta)))
    means = np.nanmean(sampled[np.isfinite(sampled).any(axis=1)], axis=1)
    return {"eligible": int(np.isfinite(delta).sum()), "draws": draws, "valid": len(means),
            "mean": float(np.nanmean(delta)) if np.isfinite(delta).any() else None,
            "percentile_95": np.percentile(means, [2.5, 97.5]).tolist() if len(means) else None}
