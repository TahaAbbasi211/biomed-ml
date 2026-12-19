from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ..data import SignalBatch
from ._split import check_feature_scope, fit_model
from .probabilities import positive_proba
from .metrics import compute_metrics


@dataclass
class HoldoutDetails:
    folds: pd.DataFrame
    model: object
    features: object
    test_features: object
    predictions: np.ndarray


def holdout_evaluate(model_factory, X, y, groups, test_groups=None,
                     train_groups=None, test_size=None, seed=42,
                     task="binary", labels=None, macro_labels=None,
                     feature_factory=None):
    """Train once on some groups and test once on other groups.

    The split is by group (for example by patient), never by row.
    Use pipeline.run_evaluation for identity-aware MIT-BIH protocols.
    Give explicit test_groups (train_groups is optional; by default the
    training part is every other group), or give test_size to pick random
    test groups. When feature_factory is provided, features are fitted on the
    training split only. Returns a one-row DataFrame.
    """
    if groups is None:
        raise ValueError("holdout evaluation needs groups")
    groups_arr = np.asarray(groups)
    g = groups_arr.astype(str)

    if test_groups is not None:
        test_mask = np.isin(g, [str(t) for t in test_groups])
        if train_groups is not None:
            train_mask = np.isin(g, [str(t) for t in train_groups])
        else:
            train_mask = ~test_mask
    elif test_size is not None:
        split_target = np.zeros(len(y)) if isinstance(X, SignalBatch) else X
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size,
                                        random_state=seed).split(split_target, y, g))
        train_mask = np.zeros(len(y), dtype=bool)
        test_mask = np.zeros(len(y), dtype=bool)
        train_mask[tr] = True
        test_mask[te] = True
    else:
        raise ValueError("Give test_groups or test_size")

    if not train_mask.any() or not test_mask.any():
        raise ValueError("The train or test part is empty; check the group names")
    if not set(g[train_mask]).isdisjoint(g[test_mask]):
        raise ValueError("A group is in both the train and the test part")

    return evaluate_partition(model_factory, X, y, groups_arr, groups_arr,
                              train_mask, test_mask, task, labels, macro_labels,
                              feature_factory)


def fit_partition(model, features, X, y, records, subjects):
    """Inputs here must already be restricted to the allowed training population."""
    check_feature_scope(features, model)
    data = X if features is None else features.fit_transform(X, y, records)
    fit_model(model, data, y, subjects)


def predict_partition(model, features, X, records):
    """Transform a complete set of independent recordings with a frozen fit."""
    data = X if features is None else features.transform(X, records)
    return data, np.asarray(model.predict(data))


def evaluate_partition(model_factory, X, y, records, subjects, train_mask, test_mask,
                       task, labels, macro_labels, feature_factory, return_details=False):
    """Fit and score validated masks. Optionally retain the fit for paired checks."""
    if task == "multiclass" and labels is None:
        labels = np.unique(y)
    features = feature_factory() if feature_factory is not None else None
    model = model_factory()
    fit_partition(model, features, X[train_mask], y[train_mask],
                  records[train_mask], subjects[train_mask])
    X_te, pred = predict_partition(model, features, X[test_mask], records[test_mask])
    proba = positive_proba(model, X_te) if task == "binary" else None
    row = {"fold": 0, "n_train": int(train_mask.sum()),
           "n_test": int(test_mask.sum()),
           **compute_metrics(y[test_mask], pred, proba, task, labels,
                             macro_labels)}
    folds = pd.DataFrame([row])
    if return_details:
        return HoldoutDetails(folds, model, features, X_te, pred)
    return folds
