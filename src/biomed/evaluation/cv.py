import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ._split import prepare_split_features
from .metrics import compute_metrics


def cross_validate(model_factory, X, y, groups=None, n_splits=5, seed=42,
                   grouped=True, task="binary", labels=None, macro_labels=None,
                   repeats=1, feature_factory=None):
    """Cross-validate a model and return one row of metrics per fold.

    grouped=True keeps all segments of one recording on the same side of the
    split (no leakage). grouped=False is a plain stratified split, kept only
    to show how much leakage inflates the score. If groups is None (one row
    per subject) a plain stratified split is used.
    repeats > 1 repeats the CV split with seeds seed, seed + 1, ... and adds a
    'repeat' column to the returned DataFrame.
    feature_factory, when provided, builds a fresh feature extractor fitted on
    each training fold only and used to transform that fold's test split.
    task is 'binary' or 'multiclass' (see compute_metrics).
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    grouped = grouped and groups is not None
    groups_arr = None if groups is None else np.asarray(groups)
    if task == "multiclass" and labels is None:
        labels = np.unique(y)

    rows = []
    for repeat in range(repeats):
        run_seed = seed + repeat
        if grouped:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                            random_state=run_seed)
            splits = splitter.split(X, y, groups_arr)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                       random_state=run_seed)
            splits = splitter.split(X, y)

        for fold, (tr, te) in enumerate(splits):
            if grouped:
                assert set(groups_arr[tr]).isdisjoint(groups_arr[te]), "group leakage!"
            X_tr, X_te = prepare_split_features(
                feature_factory, X, y, groups_arr, tr, te
            )
            model = model_factory()
            model.fit(X_tr, y[tr])
            pred = model.predict(X_te)
            proba = model.predict_proba(X_te)
            if task == "binary":
                proba = proba[:, 1]
            row = {"fold": fold}
            if repeats > 1:
                row = {"repeat": repeat, "fold": fold}
            row.update(compute_metrics(y[te], pred, proba, task, labels,
                                       macro_labels))
            rows.append(row)
    return pd.DataFrame(rows)
