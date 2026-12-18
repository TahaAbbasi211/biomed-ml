"""Leakage-free nested cross-validation for hyperparameter selection and unbiased evaluation."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold, StratifiedKFold

from ..data import SignalBatch
from ._split import feature_context, fit_model, prepare_split_features
from .metrics import compute_metrics


def _predict_aligned_proba(model, X_eval, task, labels=None, label_to_col=None):
    """Return predicted probabilities aligned to binary positive class or multiclass labels."""
    proba = model.predict_proba(X_eval)
    if task == "binary":
        classes = getattr(model, "classes_", None)
        if classes is not None:
            cls_list = [int(c) for c in classes]
            if len(cls_list) == 1:
                fill = 1.0 if cls_list[0] == 1 else 0.0
                return np.full(len(X_eval), fill, dtype=float)
            if 1 in cls_list:
                return np.asarray(proba[:, cls_list.index(1)], dtype=float)
        return np.asarray(proba[:, 1], dtype=float)

    aligned = np.zeros((len(X_eval), len(labels)), dtype=float)
    for j, cls in enumerate(model.classes_):
        c_int = int(cls)
        if c_int in label_to_col:
            aligned[:, label_to_col[c_int]] = proba[:, j]
    return aligned


def nested_cross_validate(
    model_builder,
    X,
    y,
    param_grid,
    groups=None,
    outer_splits=5,
    inner_splits=3,
    seed=42,
    grouped=True,
    task="binary",
    labels=None,
    macro_labels=None,
    scoring=None,
    feature_factory=None,
    return_oof=False,
    feature_groups=None,
):
    """Tune hyperparameters in inner CV loops and evaluate on untouched outer folds.

    Both outer and inner splits respect `groups` via `StratifiedGroupKFold` when
    `grouped=True` and `groups` is provided, and optional `feature_factory` is
    fitted strictly on each training split.
    """
    outer_k = int(outer_splits)
    inner_k = int(inner_splits)
    if outer_k < 2:
        raise ValueError(f"outer_splits must be >= 2, got {outer_splits}.")
    if inner_k < 2:
        raise ValueError(f"inner_splits must be >= 2, got {inner_splits}.")
    if task not in ("binary", "multiclass"):
        raise ValueError(f"Unknown task '{task}' (use 'binary' or 'multiclass').")

    candidates = list(ParameterGrid(param_grid or {}))
    if not candidates:
        raise ValueError("param_grid must yield at least one hyperparameter candidate.")

    y_arr = np.asarray(y)
    is_batch = isinstance(X, SignalBatch)
    X_data = X if is_batch else np.asarray(X)
    if len(X_data) != len(y_arr):
        raise ValueError(f"Length mismatch: X has {len(X_data)} rows, y has {len(y_arr)}.")

    groups_arr = None if groups is None else np.asarray(groups)
    records = feature_context(groups_arr, feature_groups, len(y_arr))
    if groups_arr is not None and len(groups_arr) != len(y_arr):
        raise ValueError(
            f"Length mismatch: groups has {len(groups_arr)} entries, y has {len(y_arr)}."
        )

    use_grouped = bool(grouped and groups_arr is not None)
    score_name = ("f1" if task == "binary" else "macro_f1") if scoring is None else str(scoring)

    if task == "multiclass":
        resolved_labels = [int(c) for c in (np.unique(y_arr) if labels is None else labels)]
        label_to_col = {c: i for i, c in enumerate(resolved_labels)}
        oof_proba = np.zeros((len(y_arr), len(resolved_labels)), dtype=float)
    else:
        resolved_labels = None
        label_to_col = None
        oof_proba = np.zeros(len(y_arr), dtype=float)
    oof_pred = np.zeros(len(y_arr), dtype=y_arr.dtype)

    split_target = np.zeros(len(y_arr)) if is_batch else X_data
    if use_grouped:
        outer_splitter = StratifiedGroupKFold(
            n_splits=outer_k, shuffle=True, random_state=int(seed)
        )
        outer_indices = outer_splitter.split(split_target, y_arr, groups_arr)
    else:
        outer_splitter = StratifiedKFold(
            n_splits=outer_k, shuffle=True, random_state=int(seed)
        )
        outer_indices = outer_splitter.split(split_target, y_arr)

    rows = []
    selected_list = []
    for fold, (tr, te) in enumerate(outer_indices):
        if use_grouped:
            assert set(groups_arr[tr]).isdisjoint(groups_arr[te]), "outer group leakage!"

        X_outer_tr = X_data[tr]
        y_outer_tr = y_arr[tr]
        g_outer_tr = None if groups_arr is None else groups_arr[tr]
        r_outer_tr = None if records is None else records[tr]
        inner_target = np.zeros(len(y_outer_tr)) if is_batch else X_outer_tr
        inner_seed = int(seed) + 100 + fold
        if use_grouped:
            inner_splitter = StratifiedGroupKFold(
                n_splits=inner_k, shuffle=True, random_state=inner_seed
            )
            inner_indices = list(inner_splitter.split(inner_target, y_outer_tr, g_outer_tr))
        else:
            inner_splitter = StratifiedKFold(
                n_splits=inner_k, shuffle=True, random_state=inner_seed
            )
            inner_indices = list(inner_splitter.split(inner_target, y_outer_tr))

        if use_grouped:
            for itr, iva in inner_indices:
                assert set(g_outer_tr[itr]).isdisjoint(g_outer_tr[iva]), "inner group leakage!"

        best_inner_score = -np.inf
        best_params = None
        for cand in candidates:
            fold_scores = []
            for itr, iva in inner_indices:
                X_itr, X_iva = prepare_split_features(
                    feature_factory, X_outer_tr, y_outer_tr, r_outer_tr, itr, iva
                )
                g_itr = None if g_outer_tr is None else g_outer_tr[itr]
                model = model_builder(cand)
                fit_model(model, X_itr, y_outer_tr[itr], g_itr)
                pred_iva = model.predict(X_iva)
                proba_iva = _predict_aligned_proba(
                    model, X_iva, task, resolved_labels, label_to_col
                )
                m = compute_metrics(
                    y_outer_tr[iva],
                    pred_iva,
                    proba_iva,
                    task=task,
                    labels=resolved_labels,
                    macro_labels=macro_labels,
                )
                if score_name not in m:
                    raise KeyError(
                        f"Unknown scoring metric '{score_name}'. Available: {list(m)}"
                    )
                fold_scores.append(float(m[score_name]))

            mean_inner = float(np.mean(fold_scores))
            if mean_inner > best_inner_score:
                best_inner_score = mean_inner
                best_params = dict(cand)

        X_tr_full, X_te_full = prepare_split_features(
            feature_factory, X_data, y_arr, records, tr, te
        )
        outer_model = model_builder(best_params)
        fit_model(outer_model, X_tr_full, y_outer_tr, g_outer_tr)
        pred_te = np.asarray(outer_model.predict(X_te_full))
        proba_te = _predict_aligned_proba(
            outer_model, X_te_full, task, resolved_labels, label_to_col
        )

        oof_pred[te] = pred_te
        oof_proba[te] = proba_te

        outer_metrics = compute_metrics(
            y_arr[te],
            pred_te,
            proba_te,
            task=task,
            labels=resolved_labels,
            macro_labels=macro_labels,
        )
        row = {
            "fold": int(fold),
            "outer_n_train": int(len(tr)),
            "outer_n_test": int(len(te)),
        }
        row.update(outer_metrics)
        row["inner_best_score"] = float(best_inner_score)
        row["selection_gap"] = float(best_inner_score - outer_metrics[score_name])
        row["selected_params"] = json.dumps(best_params, sort_keys=True)
        rows.append(row)
        selected_list.append(best_params)

    folds_df = pd.DataFrame(rows)
    if not return_oof:
        return folds_df
    return folds_df, {
        "pred": oof_pred,
        "proba": oof_proba,
        "selected_params": selected_list,
    }
