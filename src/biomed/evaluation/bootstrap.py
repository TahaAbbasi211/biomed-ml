"""Cluster-aware and paired bootstrap confidence intervals for evaluation metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score

from .metrics import compute_metrics
from .probabilities import align_predict_proba


def _normalize_binary_proba(proba, n_samples, name="proba", classes=None):
    """Supply classes for unordered columns. Legacy vectors are scores of label 1."""
    if proba is None:
        return None
    arr = np.asarray(proba, dtype=float)
    if classes is not None:
        return align_predict_proba(arr, classes, [0, 1], n_rows=n_samples)[:, 1]
    if len(arr) != n_samples:
        raise ValueError(f"Length mismatch: {name} has {len(arr)} rows, y_true has {n_samples}.")
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[1] == 2:
            return align_predict_proba(arr, [0, 1], [0, 1], n_rows=n_samples)[:, 1]
        if arr.shape[1] == 1:
            return arr[:, 0]
    raise ValueError(
        f"Binary {name} must be 1D (N,) or 2D (N, 2), got shape {arr.shape}."
    )


def _normalize_proba(proba, task, n_samples, name="proba", classes=None):
    if proba is None:
        return None
    if task == "binary":
        return _normalize_binary_proba(proba, n_samples, name=name, classes=classes)
    if classes is not None:
        raise ValueError("Explicit probability order applies only to binary bootstrap AUC")
    arr = np.asarray(proba, dtype=float)
    if len(arr) != n_samples:
        raise ValueError(f"Length mismatch: {name} has {len(arr)} rows, y_true has {n_samples}.")
    return arr


def _resolve_labels_and_indices(y_arr, preds_list, task, labels, macro_labels):
    if task == "binary":
        resolved_labels = [0, 1]
        resolved_macro = [0, 1]
        for arr_name, arr in [("y_true", y_arr)] + [(f"pred_{i}", p) for i, p in enumerate(preds_list)]:
            bad = set(np.unique(arr).tolist()) - {0, 1}
            if bad:
                raise ValueError(f"Binary {arr_name} must contain only 0/1 labels, got {sorted(bad)}.")
    else:
        if labels is None:
            combined = np.concatenate([y_arr] + preds_list)
            resolved_labels = [int(c) for c in np.unique(combined)]
        else:
            resolved_labels = [int(c) for c in labels]
        resolved_macro = (
            list(resolved_labels) if macro_labels is None else [int(c) for c in macro_labels]
        )
        label_set = set(resolved_labels)
        missing_macro = [c for c in resolved_macro if c not in label_set]
        if missing_macro:
            raise ValueError(f"macro_labels {missing_macro} missing from labels {resolved_labels}.")

    K = len(resolved_labels)
    if resolved_labels == list(range(K)):
        y_idx = y_arr.astype(np.int64, copy=False)
        pred_idxs = [p.astype(np.int64, copy=False) for p in preds_list]
    else:
        lmap = {c: i for i, c in enumerate(resolved_labels)}
        try:
            y_idx = np.array([lmap[int(v)] for v in y_arr], dtype=np.int64)
            pred_idxs = [
                np.array([lmap[int(v)] for v in p], dtype=np.int64)
                for p in preds_list
            ]
        except KeyError as exc:
            raise ValueError(
                f"Found label {exc} outside resolved labels {resolved_labels}."
            ) from exc

    label_to_idx = {c: i for i, c in enumerate(resolved_labels)}
    macro_idx = [label_to_idx[c] for c in resolved_macro]
    return resolved_labels, resolved_macro, label_to_idx, macro_idx, y_idx, pred_idxs


def _metrics_from_cm_batch(cm_b, metric_names, task, label_to_idx, macro_idx):
    """Vectorized confusion-matrix metrics across (B, K, K) bootstrap replicates."""
    total = cm_b.sum(axis=(1, 2))
    tp = np.diagonal(cm_b, axis1=1, axis2=2)  # (B, K)
    pred_pos = cm_b.sum(axis=1)               # (B, K) = TP + FP
    true_pos = cm_b.sum(axis=2)               # (B, K) = TP + FN

    acc = np.where(total > 0, tp.sum(axis=1) / np.maximum(total, 1), 0.0)
    prec_k = np.where(pred_pos > 0, tp / np.maximum(pred_pos, 1), 0.0)
    rec_k = np.where(true_pos > 0, tp / np.maximum(true_pos, 1), 0.0)
    denom = pred_pos + true_pos
    f1_k = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)

    out = {}
    for m in metric_names:
        if m == "accuracy":
            out[m] = acc
        elif task == "binary":
            if m == "precision":
                out[m] = prec_k[:, 1]
            elif m == "recall":
                out[m] = rec_k[:, 1]
            elif m == "f1":
                out[m] = f1_k[:, 1]
            elif m != "roc_auc":
                raise KeyError(f"Unsupported binary bootstrap metric '{m}'.")
        else:
            if m == "macro_precision":
                out[m] = prec_k[:, macro_idx].mean(axis=1)
            elif m == "macro_recall":
                out[m] = rec_k[:, macro_idx].mean(axis=1)
            elif m == "macro_f1":
                out[m] = f1_k[:, macro_idx].mean(axis=1)
            elif m.startswith("precision_"):
                c = int(m.split("_", 1)[1])
                out[m] = prec_k[:, label_to_idx[c]]
            elif m.startswith("recall_"):
                c = int(m.split("_", 1)[1])
                out[m] = rec_k[:, label_to_idx[c]]
            elif m.startswith("f1_"):
                c = int(m.split("_", 1)[1])
                out[m] = f1_k[:, label_to_idx[c]]
            else:
                raise KeyError(f"Unsupported multiclass bootstrap metric '{m}'.")
    return out


def _group_cm_tensor(y_idx, pred_idx, group_idx, n_groups, n_classes):
    cm_g = np.zeros((n_groups, n_classes, n_classes), dtype=np.int64)
    np.add.at(cm_g, (group_idx, y_idx, pred_idx), 1)
    return cm_g


def _summarize_distribution(estimate, vals, ci):
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 2:
        raise ValueError("Fewer than 2 valid bootstrap replicates produced.")
    alpha = (1.0 - float(ci)) * 50.0
    lo, hi = np.percentile(arr, [alpha, 100.0 - alpha])
    return {
        "estimate": float(estimate),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(np.std(arr, ddof=1)),
        "n_valid": int(len(arr)),
    }


def _compute_point_metrics(y_arr, pred_arr, proba_use, task, resolved_labels, resolved_macro):
    """Compute point estimates without requiring proba for non-AUC binary metrics."""
    proba_pt = (
        pred_arr.astype(float)
        if (task == "binary" and proba_use is None)
        else proba_use
    )
    out = compute_metrics(
        y_arr,
        pred_arr,
        proba_pt,
        task=task,
        labels=resolved_labels if task == "multiclass" else None,
        macro_labels=resolved_macro if task == "multiclass" else None,
    )
    if task == "binary" and proba_use is None:
        out.pop("roc_auc", None)
    return out


def _validate_boot_args(y_true, pred, groups, task, n_boot, ci):
    if int(n_boot) < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}.")
    ci_val = float(ci)
    if not (0.0 < ci_val < 1.0):
        raise ValueError(f"ci must be strictly between 0 and 1, got {ci}.")
    if task not in ("binary", "multiclass"):
        raise ValueError(f"Unknown task '{task}' (use 'binary' or 'multiclass').")

    y_arr = np.asarray(y_true)
    pred_arr = np.asarray(pred)
    if y_arr.ndim != 1 or pred_arr.ndim != 1:
        raise ValueError("y_true and pred must be 1D arrays.")
    if len(y_arr) != len(pred_arr):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_arr)} rows, pred has {len(pred_arr)}."
        )
    if len(y_arr) == 0:
        raise ValueError("Cannot bootstrap empty predictions.")

    groups_arr = None if groups is None else np.asarray(groups)
    if groups_arr is not None and len(groups_arr) != len(y_arr):
        raise ValueError(
            f"Length mismatch: groups has {len(groups_arr)} entries, y_true has {len(y_arr)}."
        )
    return y_arr, pred_arr, groups_arr


def bootstrap_metric_ci(
    y_true,
    pred,
    proba=None,
    groups=None,
    metrics=None,
    task="binary",
    labels=None,
    macro_labels=None,
    n_boot=1000,
    ci=0.95,
    seed=42,
    proba_classes=None,
):
    """Clustered percentile CIs. Binary matrices default to ordered [0, 1]."""
    y_arr, pred_arr, groups_arr = _validate_boot_args(
        y_true, pred, groups, task, n_boot, ci
    )
    proba_use = _normalize_proba(proba, task, len(y_arr), classes=proba_classes)

    resolved_labels, resolved_macro, label_to_idx, macro_idx, y_idx, [p_idx] = (
        _resolve_labels_and_indices(y_arr, [pred_arr], task, labels, macro_labels)
    )
    K = len(resolved_labels)

    if metrics is None:
        if task == "binary":
            metric_list = (
                ["accuracy", "precision", "recall", "f1", "roc_auc"]
                if proba_use is not None
                else ["accuracy", "precision", "recall", "f1"]
            )
        else:
            metric_list = ["accuracy", "macro_f1"] + [f"f1_{c}" for c in resolved_macro]
    else:
        metric_list = list(metrics)
        if not metric_list:
            raise ValueError("metrics must be non-empty.")

    if "roc_auc" in metric_list:
        if task != "binary":
            raise ValueError("Bootstrap 'roc_auc' is supported only for binary tasks.")
        if proba_use is None:
            raise ValueError("proba is required when 'roc_auc' is requested.")

    point = _compute_point_metrics(
        y_arr, pred_arr, proba_use, task, resolved_labels, resolved_macro
    )
    for m in metric_list:
        if m not in point:
            raise KeyError(f"Unknown metric '{m}'. Available: {list(point)}")

    n_samples = len(y_arr)
    B = int(n_boot)
    rng = np.random.default_rng(seed)
    need_roc = "roc_auc" in metric_list
    cm_metric_names = [m for m in metric_list if m != "roc_auc"]
    roc_vals = []

    if groups_arr is not None:
        uniq, group_idx = np.unique(groups_arr, return_inverse=True)
        G = len(uniq)
        draws = rng.integers(0, G, size=(B, G))
        W = np.zeros((B, G), dtype=np.int64)
        np.add.at(W, (np.arange(B)[:, None], draws), 1)
        cm_g = _group_cm_tensor(y_idx, p_idx, group_idx, G, K)
        cm_b = np.einsum("bg,gij->bij", W, cm_g)
        cm_dists = _metrics_from_cm_batch(
            cm_b, cm_metric_names, task, label_to_idx, macro_idx
        )
        if need_roc:
            pos_mask = y_idx == 1
            neg_mask = y_idx == 0
            for b in range(B):
                row_w = W[b, group_idx]
                if row_w[pos_mask].sum() == 0 or row_w[neg_mask].sum() == 0:
                    continue
                roc_vals.append(roc_auc_score(y_idx, proba_use, sample_weight=row_w))
        n_units = G
    else:
        n_units = n_samples
        if not need_roc:
            cm_tot = np.zeros((K, K), dtype=np.int64)
            np.add.at(cm_tot, (y_idx, p_idx), 1)
            probs = cm_tot.ravel() / float(n_samples)
            cm_b = rng.multinomial(n_samples, probs, size=B).reshape(B, K, K)
            cm_dists = _metrics_from_cm_batch(
                cm_b, cm_metric_names, task, label_to_idx, macro_idx
            )
        else:
            cm_b = np.zeros((B, K, K), dtype=np.int64)
            flat_pair = y_idx * K + p_idx
            pos_mask = y_idx == 1
            neg_mask = y_idx == 0
            for b in range(B):
                idx = rng.integers(0, n_samples, size=n_samples)
                row_w = np.bincount(idx, minlength=n_samples)
                cm_b[b] = np.bincount(
                    flat_pair, weights=row_w, minlength=K * K
                ).reshape(K, K)
                if row_w[pos_mask].sum() > 0 and row_w[neg_mask].sum() > 0:
                    roc_vals.append(roc_auc_score(y_idx, proba_use, sample_weight=row_w))
            cm_dists = _metrics_from_cm_batch(
                cm_b, cm_metric_names, task, label_to_idx, macro_idx
            )

    summary_metrics = {}
    for m in metric_list:
        vals = roc_vals if m == "roc_auc" else cm_dists[m]
        summary_metrics[m] = _summarize_distribution(point[m], vals, ci)

    return {
        "n_samples": int(n_samples),
        "n_units": int(n_units),
        "clustered": bool(groups_arr is not None),
        "n_boot": int(B),
        "ci": float(ci),
        "metrics": summary_metrics,
    }


def paired_bootstrap_diff(
    y_true,
    pred_a,
    pred_b,
    proba_a=None,
    proba_b=None,
    groups=None,
    metric="f1",
    task="binary",
    labels=None,
    macro_labels=None,
    n_boot=1000,
    ci=0.95,
    seed=42,
    proba_a_classes=None,
    proba_b_classes=None,
):
    """Paired bootstrap CI and two-sided p-value for metric(B) - metric(A)."""
    y_arr, pred_a_arr, groups_arr = _validate_boot_args(
        y_true, pred_a, groups, task, n_boot, ci
    )
    pred_b_arr = np.asarray(pred_b)
    if pred_b_arr.ndim != 1 or len(pred_b_arr) != len(y_arr):
        raise ValueError(
            f"Length mismatch: pred_b has {len(pred_b_arr)} rows, y_true has {len(y_arr)}."
        )
    proba_a_use = _normalize_proba(proba_a, task, len(y_arr), "proba_a", proba_a_classes)
    proba_b_use = _normalize_proba(proba_b, task, len(y_arr), "proba_b", proba_b_classes)

    if metric == "roc_auc":
        if task != "binary":
            raise ValueError("Paired bootstrap 'roc_auc' is supported only for binary tasks.")
        if proba_a_use is None or proba_b_use is None:
            raise ValueError("Both proba_a and proba_b are required when metric='roc_auc'.")

    resolved_labels, resolved_macro, label_to_idx, macro_idx, y_idx, [pa_idx, pb_idx] = (
        _resolve_labels_and_indices(
            y_arr, [pred_a_arr, pred_b_arr], task, labels, macro_labels
        )
    )
    K = len(resolved_labels)

    m_a = _compute_point_metrics(
        y_arr, pred_a_arr, proba_a_use, task, resolved_labels, resolved_macro
    )
    m_b = _compute_point_metrics(
        y_arr, pred_b_arr, proba_b_use, task, resolved_labels, resolved_macro
    )
    if metric not in m_a or metric not in m_b:
        raise KeyError(f"Unknown metric '{metric}'. Available: {list(m_a)}")

    est_a = float(m_a[metric])
    est_b = float(m_b[metric])
    point_diff = est_b - est_a

    n_samples = len(y_arr)
    B = int(n_boot)
    rng = np.random.default_rng(seed)

    if groups_arr is not None:
        uniq, group_idx = np.unique(groups_arr, return_inverse=True)
        G = len(uniq)
        draws = rng.integers(0, G, size=(B, G))
        W = np.zeros((B, G), dtype=np.int64)
        np.add.at(W, (np.arange(B)[:, None], draws), 1)
        if metric == "roc_auc":
            pos_mask = y_idx == 1
            neg_mask = y_idx == 0
            diffs = []
            for b in range(B):
                row_w = W[b, group_idx]
                if row_w[pos_mask].sum() == 0 or row_w[neg_mask].sum() == 0:
                    continue
                sa = roc_auc_score(y_idx, proba_a_use, sample_weight=row_w)
                sb = roc_auc_score(y_idx, proba_b_use, sample_weight=row_w)
                diffs.append(sb - sa)
            diffs_arr = np.asarray(diffs, dtype=float)
        else:
            cm_g_a = _group_cm_tensor(y_idx, pa_idx, group_idx, G, K)
            cm_g_b = _group_cm_tensor(y_idx, pb_idx, group_idx, G, K)
            cm_b_a = np.einsum("bg,gij->bij", W, cm_g_a)
            cm_b_b = np.einsum("bg,gij->bij", W, cm_g_b)
            sa = _metrics_from_cm_batch(cm_b_a, [metric], task, label_to_idx, macro_idx)[metric]
            sb = _metrics_from_cm_batch(cm_b_b, [metric], task, label_to_idx, macro_idx)[metric]
            diffs_arr = sb - sa
        n_units = G
    else:
        n_units = n_samples
        if metric == "roc_auc":
            pos_mask = y_idx == 1
            neg_mask = y_idx == 0
            diffs = []
            for _ in range(B):
                idx = rng.integers(0, n_samples, size=n_samples)
                row_w = np.bincount(idx, minlength=n_samples)
                if row_w[pos_mask].sum() == 0 or row_w[neg_mask].sum() == 0:
                    continue
                sa = roc_auc_score(y_idx, proba_a_use, sample_weight=row_w)
                sb = roc_auc_score(y_idx, proba_b_use, sample_weight=row_w)
                diffs.append(sb - sa)
            diffs_arr = np.asarray(diffs, dtype=float)
        else:
            joint = np.zeros((K, K, K), dtype=np.int64)
            np.add.at(joint, (y_idx, pa_idx, pb_idx), 1)
            probs = joint.ravel() / float(n_samples)
            draws_joint = rng.multinomial(n_samples, probs, size=B).reshape(B, K, K, K)
            cm_b_a = draws_joint.sum(axis=3)
            cm_b_b = draws_joint.sum(axis=2)
            sa = _metrics_from_cm_batch(cm_b_a, [metric], task, label_to_idx, macro_idx)[metric]
            sb = _metrics_from_cm_batch(cm_b_b, [metric], task, label_to_idx, macro_idx)[metric]
            diffs_arr = sb - sa

    stats = _summarize_distribution(point_diff, diffs_arr, ci)
    n_valid = stats["n_valid"]
    # Phipson & Smyth (2010) Monte Carlo exact two-sided p-value with +1 pseudo-count.
    n_le = int(np.sum(diffs_arr <= 0.0))
    n_ge = int(np.sum(diffs_arr >= 0.0))
    p_value = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (n_valid + 1)))

    return {
        "metric": str(metric),
        "estimate_a": est_a,
        "estimate_b": est_b,
        "diff": stats["estimate"],
        "ci_low": stats["ci_low"],
        "ci_high": stats["ci_high"],
        "se": stats["se"],
        "p_value": p_value,
        "n_samples": int(n_samples),
        "n_units": int(n_units),
        "clustered": bool(groups_arr is not None),
        "n_boot": int(B),
        "n_valid": n_valid,
        "ci": float(ci),
    }
