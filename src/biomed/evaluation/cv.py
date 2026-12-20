import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ..data import SignalBatch
from ._split import fold_evidence, require_disjoint, validate_groups
from ._split import feature_context, fit_model, prepare_split_features
from .probabilities import model_proba, positive_proba
from .metrics import compute_metrics


def cross_validate(model_factory, X, y, groups=None, n_splits=5, seed=42,
                   grouped=True, task="binary", labels=None, macro_labels=None,
                   repeats=1, feature_factory=None, feature_groups=None):
    """Cross-validate a model and return one row of metrics per fold.

    grouped=True keeps each supplied group together. For MIT-BIH pass subjects
    as groups and record IDs as feature_groups. A plain stratified split is kept
    for leakage demonstrations (grouped=False). If groups is None (one row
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
    groups_arr = None if groups is None else validate_groups(groups, len(y))
    records = feature_context(groups_arr, feature_groups, len(y))
    if task == "multiclass" and labels is None:
        labels = np.unique(y)

    split_target = np.zeros(len(y)) if isinstance(X, SignalBatch) else X
    rows, evidence = [], []
    for repeat in range(repeats):
        run_seed = seed + repeat
        if grouped:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                            random_state=run_seed)
            splits = splitter.split(split_target, y, groups_arr)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                       random_state=run_seed)
            splits = splitter.split(split_target, y)

        for fold, (tr, te) in enumerate(splits):
            if grouped:
                require_disjoint(groups_arr, tr, te)
            model = model_factory()
            X_tr, X_te = prepare_split_features(
                feature_factory, X, y, records, tr, te, model
            )
            g_tr = None if groups_arr is None else groups_arr[tr]
            fit_model(model, X_tr, y[tr], g_tr)
            pred = model.predict(X_te)
            proba = (positive_proba(model, X_te) if task == "binary"
                     else model_proba(model, X_te, labels))
            row = {"fold": fold}
            if repeats > 1:
                row = {"repeat": repeat, "fold": fold}
            row.update(compute_metrics(y[te], pred, proba, task, labels,
                                       macro_labels))
            rows.append(row)
            evidence.append(fold_evidence(X_tr, tr, te))
    folds = pd.DataFrame(rows)
    folds.attrs["partitions"] = evidence
    return folds
