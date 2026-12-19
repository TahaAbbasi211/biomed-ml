"""Outer evaluation of an inner hyperparameter-selection procedure."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold, StratifiedKFold

from ..data import SignalBatch
from ._split import feature_context, fit_model, json_metadata, prepare_split_features
from .metrics import compute_metrics
from .probabilities import model_proba, positive_proba


def _predict_aligned_proba(model, X_eval, task, labels=None):
    """Return predicted probabilities aligned to binary positive class or multiclass labels."""
    return positive_proba(model, X_eval) if task == "binary" else model_proba(model, X_eval, labels)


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
        resolved_labels = list(np.unique(y_arr) if labels is None else labels)
        oof_proba = np.zeros((len(y_arr), len(resolved_labels)), dtype=float)
    else:
        resolved_labels = None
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

    selection_audit = []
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
        scores = []
        for cand in candidates:
            fold_scores = []
            for itr, iva in inner_indices:
                model = model_builder(cand)
                X_itr, X_iva = prepare_split_features(
                    feature_factory, X_outer_tr, y_outer_tr, r_outer_tr, itr, iva, model
                )
                g_itr = None if g_outer_tr is None else g_outer_tr[itr]
                fit_model(model, X_itr, y_outer_tr[itr], g_itr)
                pred_iva = model.predict(X_iva)
                proba_iva = _predict_aligned_proba(
                    model, X_iva, task, resolved_labels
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
            scores.append(dict(params=dict(cand), fold_scores=fold_scores, mean=mean_inner))
            if mean_inner > best_inner_score:
                best_inner_score = mean_inner
                best_params = dict(cand)

        outer_model = model_builder(best_params)
        X_tr_full, X_te_full = prepare_split_features(
            feature_factory, X_data, y_arr, records, tr, te, outer_model
        )
        fit_model(outer_model, X_tr_full, y_outer_tr, g_outer_tr)
        if use_grouped:
            from .calibration_cv import split_info
            selection_audit.append(dict(
                **split_info(groups_arr, tr, te), candidates=scores, selected=best_params,
                inner=[split_info(g_outer_tr, a, b) for a, b in inner_indices],
                early_stopping=getattr(outer_model, "early_stopping", None),
                refit_iterations=getattr(outer_model, "n_iter_", None)))
        pred_te = np.asarray(outer_model.predict(X_te_full))
        proba_te = _predict_aligned_proba(
            outer_model, X_te_full, task, resolved_labels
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
        params = json_metadata(best_params)
        row["selected_params"] = json.dumps(params, sort_keys=True, allow_nan=False)
        rows.append(row)
        selected_list.append(params)

    folds_df = pd.DataFrame(rows)
    if selection_audit:
        folds_df.attrs["selection_audit"] = json_metadata(selection_audit)
    if not return_oof:
        return folds_df
    return folds_df, {
        "pred": oof_pred,
        "proba": oof_proba,
        "selected_params": selected_list,
    }


def select_histgb_iterations(builder, X, y, metadata, candidates, *, n_splits=3,
                             seed=42, feature_factory=None):
    """Select on the supplied training population only, then refit on all of it.

    For fixed HistGB settings without stopping, candidate models are prefixes
    of the longest boosting sequence. Use staged predictions to share that fit.
    Labels must follow the ECG encoding 0..3. Scores are selection evidence only.
    Returns the fitted estimator, its fitted feature extractor and a split audit.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score

    from .calibration_cv import grouped_splits, split_info
    from .holdout import fit_partition

    g, records = metadata.subject_ids, metadata.record_ids
    y = np.asarray(y)
    metadata.validate_alignment(X, y, records)
    grid = sorted(set(candidates))
    if not grid or any(not isinstance(i, int) or i < 1 for i in grid):
        raise ValueError("Expected positive iteration counts")
    if not set(y).issubset(range(4)):
        raise ValueError("Expected ECG labels 0..3")

    def fit(rows, count):
        est = builder({"max_iter": count})
        if not isinstance(est, HistGradientBoostingClassifier) or est.early_stopping is not False:
            raise ValueError("Use HistGradientBoosting with early_stopping=False")
        features = feature_factory() if feature_factory else None
        fit_partition(est, features, X[rows], y[rows], records[rows], g[rows])
        if est.n_iter_ != count or est.do_early_stopping_:
            raise RuntimeError("Unexpected internal iteration selection")
        return est, features

    folds = []
    for tr, va in grouped_splits(y, g, n_splits, seed):
        est, fe = fit(tr, grid[-1])
        data = X[va] if fe is None else fe.transform(X[va], records[va])
        scores = [float(f1_score(y[va], pred, labels=[0, 1, 2], average="macro",
                                 zero_division=0))
                  for i, pred in enumerate(est.staged_predict(data), 1) if i in grid]
        if len(scores) != len(grid):
            raise RuntimeError("Missing candidate scores")
        folds.append(dict(**split_info(g, tr, va), scores=scores))
    means = np.mean([f["scores"] for f in folds], axis=0)
    chosen = grid[int(np.argmax(means))]
    est, fe = fit(slice(None), chosen)
    audit = dict(folds=folds, candidates=grid, mean_scores=means.tolist(),
                 selected_max_iter=chosen, refit_iterations=est.n_iter_,
                 early_stopping=False, train_subjects=np.unique(g).tolist(),
                 n_train_subjects=len(np.unique(g)), n_samples=len(y),
                 objective="Mean grouped fold NSV macro F1, ties to fewer iterations")
    return est, fe, json_metadata(audit)
