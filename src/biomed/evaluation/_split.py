"""Internal split-feature and fitting helpers for leakage-free evaluation."""

import numpy as np


def feature_context(groups, feature_groups, n):
    """Keep legacy grouping unless separate record contexts are supplied."""
    if feature_groups is None:
        return groups
    records = np.asarray(feature_groups)
    if records.shape != (n,):
        raise ValueError("Feature groups must have one record ID per row")
    return records


def prepare_split_features(feature_factory, X, y, groups, tr, te):
    """Fit features on the training indices only and transform train/test splits."""
    if feature_factory is None:
        return X[tr], X[te]
    fe = feature_factory()
    g_tr = None if groups is None else groups[tr]
    g_te = None if groups is None else groups[te]
    return fe.fit_transform(X[tr], y[tr], g_tr), fe.transform(X[te], g_te)


def fit_model(model, X_tr, y_tr, groups_tr=None):
    """Fit model, passing groups only if the model declares accepts_groups=True."""
    if groups_tr is not None and getattr(model, "accepts_groups", False):
        return model.fit(X_tr, y_tr, groups=groups_tr)
    return model.fit(X_tr, y_tr)

