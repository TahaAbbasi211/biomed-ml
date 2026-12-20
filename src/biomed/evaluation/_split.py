"""Fit only inside the permitted population, preserving recording context."""
import numpy as np
from sklearn.pipeline import Pipeline

from ..artifacts import arrays_digest
from ..data import SignalBatch


def require_disjoint(groups, tr, te):
    if not len(tr) or not len(te) or not set(groups[tr]).isdisjoint(groups[te]):
        raise ValueError("Empty fold or group overlap in grouped evaluation")


def input_schema(data):
    """Describe the actual model input after feature extraction, before sklearn steps."""
    if isinstance(data, SignalBatch):
        return dict(n_features=data.total_features, signal_shape=list(data.shape[1:]),
                    n_aux=data.n_aux, signal_names=data.signal_names, aux_names=data.aux_names)
    return dict(n_features=int(np.prod(np.shape(data)[1:])), signal_shape=None, n_aux=0)


def fold_evidence(data, tr, te):
    """Hash row membership relative to the ordered input digest without exporting IDs."""
    return dict(train_sha256=arrays_digest(np.asarray(tr, dtype="<i8")),
                test_sha256=arrays_digest(np.asarray(te, dtype="<i8")),
                model_input=input_schema(data))


def json_metadata(value):
    """Convert NumPy audit values without changing dimensions or masking NaNs.

    Apply only to report metadata. Prediction arrays remain NumPy arrays.
    Strict JSON writers must use allow_nan=False.
    """
    if isinstance(value, np.ndarray):
        return json_metadata(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {json_metadata(k): json_metadata(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_metadata(v) for v in value]
    return value


def validate_groups(groups, n):
    """Reject missing or misaligned group IDs before any internal split."""
    g = np.asarray(groups)
    if g.dtype.kind in "US" and not isinstance(groups, np.ndarray):
        if any(v is None or not isinstance(v, (str, np.str_)) for v in groups):
            raise ValueError("Mixed or missing group identity")
    if g.shape != (n,) or not n:
        raise ValueError("Expected one group per sample")
    if any(v is None or (isinstance(v, str) and not v.strip()) or
           (isinstance(v, (float, np.floating)) and not np.isfinite(v)) for v in g):
        raise ValueError("Missing or non-finite group identity")
    return g


def feature_context(groups, feature_groups, n):
    """Keep legacy grouping unless separate record contexts are supplied."""
    return groups if feature_groups is None else validate_groups(feature_groups, n)


def group_parameter(model):
    """Route sklearn's explicit step__groups fit parameter through nested pipelines."""
    if isinstance(model, Pipeline):
        name, final = model.steps[-1]
        param = group_parameter(final)
        return f"{name}__{param}" if param else None
    return "groups" if getattr(model, "accepts_groups", False) else None


def internal_validation(model):
    if isinstance(model, Pipeline):
        return internal_validation(model.steps[-1][1])
    return getattr(model, "internal_validation", False)


def check_feature_scope(features, model):
    if not getattr(features, "is_stateful", False) or not internal_validation(model):
        return
    # Fresh extractors and estimators belong to this fit. Defer waveform scaling
    # to the CNN clone, which knows its actual early-stopping training rows.
    from ..features.signal import SignalWaveformFeatures
    final = model
    while isinstance(final, Pipeline) or hasattr(final, "base"):
        final = final.steps[-1][1] if isinstance(final, Pipeline) else final.base
    parts = getattr(features, "extractors", [features])
    waves = [p for p in parts if isinstance(p, SignalWaveformFeatures)]
    if hasattr(final, "normalize_signal") and waves and all(p.normalize == "fold" for p in waves):
        final.normalize_signal = True
        for wave in waves:
            wave.normalize = "none"
    if features.is_stateful:
        raise ValueError("Stateful features before internal validation are unsafe. "
                         "Fit them within each split or use model-side normalization.")


def prepare_split_features(feature_factory, X, y, groups, tr, te, model=None):
    """Use training rows for fitting and recording IDs for both transforms."""
    if feature_factory is None:
        return X[tr], X[te]
    fe = feature_factory()
    check_feature_scope(fe, model)
    g_tr = None if groups is None else groups[tr]
    g_te = None if groups is None else groups[te]
    return fe.fit_transform(X[tr], y[tr], g_tr), fe.transform(X[te], g_te)


def fit_model(model, X_tr, y_tr, groups_tr=None, **fit_params):
    """Forward groups only to supported estimators. Never retry a failed fit."""
    n = X_tr.shape[0] if hasattr(X_tr, "shape") else len(X_tr)
    if n != len(y_tr):
        raise ValueError("Training data and target lengths differ")
    step = model
    while isinstance(step, Pipeline):
        if internal_validation(step) and any(t is not None and t != "passthrough"
                                             for _, t in step.steps[:-1]):
            raise ValueError("Preprocessing before internal validation is unsafe. "
                             "Place preprocessing inside the cloned calibration base.")
        step = step.steps[-1][1]
    if groups_tr is not None:
        g = validate_groups(groups_tr, len(y_tr))
        param = group_parameter(model)
        if not param and internal_validation(model):
            raise ValueError("Internal validation estimator lacks a supported groups route")
        if param:
            fit_params[param] = g
    return model.fit(X_tr, y_tr, **fit_params)

