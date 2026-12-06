import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ..data import SignalBatch
from ._split import fit_model, prepare_split_features
from .metrics import compute_metrics


def holdout_evaluate(model_factory, X, y, groups, test_groups=None,
                     train_groups=None, test_size=None, seed=42,
                     task="binary", labels=None, macro_labels=None,
                     feature_factory=None):
    """Train once on some groups and test once on other groups.

    The split is by group (for example by patient), never by row.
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

    if task == "multiclass" and labels is None:
        labels = np.unique(y)

    X_tr, X_te = prepare_split_features(
        feature_factory, X, y, groups_arr, train_mask, test_mask
    )
    model = model_factory()
    fit_model(model, X_tr, y[train_mask], groups_arr[train_mask])
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)
    if task == "binary":
        proba = proba[:, 1]
    row = {"fold": 0, "n_train": int(train_mask.sum()),
           "n_test": int(test_mask.sum()),
           **compute_metrics(y[test_mask], pred, proba, task, labels,
                             macro_labels)}
    return pd.DataFrame([row])
