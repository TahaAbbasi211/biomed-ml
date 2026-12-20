import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ..data import SignalBatch
from ._split import (feature_context, fit_model, prepare_split_features,
                     require_disjoint, validate_groups)
from .probabilities import model_proba, positive_proba


def out_of_fold_proba(model_factory, X, y, groups=None, n_splits=5, seed=42,
                      feature_factory=None, feature_groups=None):
    """Probability of class 1 for every sample, predicted by a model that
    never saw that sample (group-aware when groups are given)."""
    groups_arr = None if groups is None else validate_groups(groups, len(y))
    records = feature_context(groups_arr, feature_groups, len(y))
    split_target = np.zeros(len(y)) if isinstance(X, SignalBatch) else X
    proba = np.zeros(len(y))
    if groups_arr is None:
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                 random_state=seed).split(split_target, y)
    else:
        splits = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                      random_state=seed).split(split_target, y, groups_arr)
    for tr, te in splits:
        if groups_arr is not None:
            require_disjoint(groups_arr, tr, te)
        model = model_factory()
        X_tr, X_te = prepare_split_features(
            feature_factory, X, y, records, tr, te, model
        )
        g_tr = None if groups_arr is None else groups_arr[tr]
        fit_model(model, X_tr, y[tr], g_tr)
        proba[te] = positive_proba(model, X_te)
    return proba


def out_of_fold_proba_multiclass(model_factory, X, y, groups=None, n_splits=5,
                                 seed=42, labels=None, feature_factory=None,
                                 feature_groups=None):
    """Full (n_samples, n_classes) out-of-fold probability matrix.

    Uses StratifiedGroupKFold when groups are provided so all samples of a
    patient/recording stay in the same fold. Handles folds where a rare class
    is absent from the training split by leaving that column at zero.
    """
    if not isinstance(X, SignalBatch):
        X = np.asarray(X)
    y = np.asarray(y)
    groups_arr = None if groups is None else validate_groups(groups, len(y))
    records = feature_context(groups_arr, feature_groups, len(y))
    split_target = np.zeros(len(y)) if isinstance(X, SignalBatch) else X
    if labels is None:
        labels = list(np.unique(y))
    else:
        labels = list(labels)
    if not set(y).issubset(labels):
        raise ValueError("Unknown labels in OOF target")

    proba = np.zeros((len(y), len(labels)), dtype=float)
    if groups_arr is None:
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                 random_state=seed).split(split_target, y)
    else:
        splits = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                      random_state=seed).split(split_target, y, groups_arr)
    for tr, te in splits:
        if groups_arr is not None:
            require_disjoint(groups_arr, tr, te)
        model = model_factory()
        X_tr, X_te = prepare_split_features(
            feature_factory, X, y, records, tr, te, model
        )
        g_tr = None if groups_arr is None else groups_arr[tr]
        fit_model(model, X_tr, y[tr], g_tr)
        proba[te] = model_proba(model, X_te, labels)
    return proba
