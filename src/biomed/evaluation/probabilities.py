"""Probability columns always follow the estimator's declared class order."""
import numpy as np


def class_order(labels):
    """Validate an explicit one-dimensional vocabulary without sorting it."""
    a = np.asarray(labels)
    if a.ndim == 1 and a.dtype.kind == "U" and not isinstance(labels, np.ndarray):
        if any(not isinstance(v, (str, np.str_)) for v in labels):
            raise ValueError("Mixed or missing class label")
    if a.ndim != 1 or not len(a):
        raise ValueError("Expected a nonempty class vector")
    if any(v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v))
           for v in a):
        raise ValueError("Invalid class label")
    if len(set(a)) != len(a):
        raise ValueError("Duplicate class labels")
    return a


def validate_proba(proba, n_rows=None, n_classes=None):
    """Check the simplex including float32 softmax tolerance. Never repair input."""
    p = np.asarray(proba, dtype=float)
    if p.ndim != 2 or not p.shape[1]:
        raise ValueError("Expected a two-dimensional probability matrix")
    if n_rows is not None and len(p) != n_rows:
        raise ValueError("Incorrect probability row count")
    if n_classes is not None and p.shape[1] != n_classes:
        raise ValueError("Probability columns disagree with classes_")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.allclose(p.sum(axis=1), 1., atol=1e-6, rtol=0):
        raise ValueError("Probability rows must sum to one")
    return p


def align_predict_proba(proba, source_classes, target_classes, *, n_rows=None):
    """Reorder by label, adding zeros only for classes absent from the source."""
    source = class_order(source_classes)
    target = class_order(target_classes)
    p = validate_proba(proba, n_rows, len(source))
    columns = {c: i for i, c in enumerate(target)}
    unknown = set(source) - columns.keys()
    if unknown:
        raise ValueError(f"Unknown probability classes {unknown}")
    if np.array_equal(source, target):
        return p
    aligned = np.zeros((len(p), len(target)))
    aligned[:, [columns[c] for c in source]] = p
    return aligned


def model_proba(model, X, labels=None):
    """Validate a fitted model's contract before consumers access any column."""
    source = model.classes_
    n = X.shape[0] if hasattr(X, "shape") else len(X)
    return align_predict_proba(model.predict_proba(X), source,
                               source if labels is None else labels, n_rows=n)


def positive_proba(model, X):
    """Probability of label 1 for the framework's binary targets 0 and 1."""
    return model_proba(model, X, [0, 1])[:, 1]
