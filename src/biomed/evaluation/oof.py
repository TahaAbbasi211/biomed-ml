import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def out_of_fold_proba(model_factory, X, y, groups=None, n_splits=5, seed=42):
    """Probability of class 1 for every sample, predicted by a model that
    never saw that sample (group-aware when groups are given)."""
    proba = np.zeros(len(y))
    if groups is None:
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                 random_state=seed).split(X, y)
    else:
        splits = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                      random_state=seed).split(X, y, groups)
    for tr, te in splits:
        if groups is not None:
            assert set(groups[tr]).isdisjoint(groups[te]), "group leakage!"
        model = model_factory()
        model.fit(X[tr], y[tr])
        proba[te] = model.predict_proba(X[te])[:, 1]
    return proba


def out_of_fold_proba_multiclass(model_factory, X, y, groups=None, n_splits=5,
                                 seed=42, labels=None):
    """Full (n_samples, n_classes) out-of-fold probability matrix.

    Uses StratifiedGroupKFold when groups are provided so all samples of a
    patient/recording stay in the same fold. Handles folds where a rare class
    is absent from the training split by leaving that column at zero.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    groups_arr = None if groups is None else np.asarray(groups)
    if labels is None:
        labels = list(np.unique(y))
    else:
        labels = list(labels)
    label_to_col = {c: i for i, c in enumerate(labels)}

    proba = np.zeros((len(y), len(labels)), dtype=float)
    if groups_arr is None:
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                 random_state=seed).split(X, y)
    else:
        splits = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                      random_state=seed).split(X, y, groups_arr)
    for tr, te in splits:
        if groups_arr is not None:
            assert set(groups_arr[tr]).isdisjoint(groups_arr[te]), "group leakage!"
        model = model_factory()
        model.fit(X[tr], y[tr])
        p = model.predict_proba(X[te])
        for j, cls in enumerate(model.classes_):
            if cls in label_to_col:
                proba[te, label_to_col[cls]] = p[:, j]
    return proba
