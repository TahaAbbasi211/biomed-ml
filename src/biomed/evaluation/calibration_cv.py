"""Nested calibration with a fresh grouped inner OOF matrix per outer fit."""
import time

import numpy as np
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from ..models.calibrated import CalibrationMap, brier_score_multiclass
from ..models.weighted import UnsupportedDecisionError, weighted_decision_indices
from ._split import json_metadata, validate_groups
from .holdout import fit_partition
from .metrics import ecg_metrics
from .probabilities import class_order, model_proba, validate_proba

S_GRID = (0.25, 0.4, 0.5, 0.65, 0.8, 1., 1.5, 2., 3., 4., 6., 8., 12.)
V_GRID = (0.5, 0.75, 1., 1.5, 2.)


def grouped_splits(y, groups, k, seed, fixed=None):
    """Validate full partition membership, including supplied perturbation-test splits."""
    g = validate_groups(groups, len(y))
    if not 2 <= k <= len(np.unique(g)):
        raise ValueError("Insufficient independent subjects for grouped CV")
    if fixed is None:
        fixed = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(
            np.zeros(len(y)), y, g)
    splits = []
    seen = np.zeros(len(y), dtype=int)
    for a, b in fixed:
        tr, va = np.asarray(a), np.asarray(b)
        if (not len(tr) or not len(va) or tr.dtype.kind not in "iu" or va.dtype.kind not in "iu"
                or not np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(y)))):
            raise ValueError("Invalid train/validation membership")
        if not set(g[tr]).isdisjoint(g[va]):
            raise ValueError("Subject overlap between fit and validation")
        seen[va] += 1
        splits.append((tr, va))
    if len(splits) != k or not np.all(seen == 1):
        raise ValueError("Each sample must have exactly one OOF prediction")
    return splits


def split_info(groups, tr, va):
    """Record the exact independent units behind a split."""
    a, b = np.unique(groups[tr]), np.unique(groups[va])
    return dict(train_subjects=a.tolist(), validation_subjects=b.tolist(),
                n_train_subjects=len(a), n_validation_subjects=len(b),
                subject_overlap_count=len(np.intersect1d(a, b)),
                n_train=len(tr), n_validation=len(va))


def audit_dependencies(outer_validation, fit_groups):
    """Reject any training ancestor of a calibration score that saw outer subjects."""
    held = set(outer_validation)
    for subjects in fit_groups:
        overlap = held.intersection(subjects)
        if overlap:
            raise ValueError(f"Outer validation subjects in calibration model fits: {overlap}")


def select_weights(y, proba, f_weight=1.):
    """Joint training criterion on inner predictions. Ties use S F1 then grid order."""
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or y.dtype.kind not in "iu" or not set(y).issubset(range(4)):
        raise ValueError("Expected ECG target indices in 0..3")
    p = validate_proba(proba, len(y), 4)
    if not np.isfinite(f_weight) or f_weight < 0:
        raise ValueError("Invalid F weight")
    best = (-1., -1.)
    for s in S_GRID:
        for v in V_GRID:
            weights = [1., s, v, float(f_weight)]
            try:
                pred = weighted_decision_indices(p, weights)
            except UnsupportedDecisionError as exc:
                # All S and V candidates are strictly positive. Changing them
                # cannot restore support for an F-only row when F is suppressed.
                raise UnsupportedDecisionError(
                    f"Unsupported ECG grid with fixed F={f_weight}: {exc}") from exc
            cm = np.bincount(4 * y + pred, minlength=16).reshape(4, 4)
            f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
            objective = (f1[:3].mean(), f1[1])
            if objective > best:
                best, selected = objective, weights
    return selected


def reliability(y, p, column=None, bins=10):
    """Equal-width bins [left, right), including 1 in the final bin."""
    confidence = p.max(axis=1) if column is None else p[:, column]
    hits = y == (p.argmax(axis=1) if column is None else column)
    indices = np.searchsorted(np.linspace(0, 1, bins + 1)[1:-1], confidence, side="right")
    rows = []
    for i in range(bins):
        mask = indices == i
        if mask.any():
            rows.append(dict(bin=i, count=int(mask.sum()), predicted=float(confidence[mask].mean()),
                             observed=float(hits[mask].mean())))
    return rows, sum(r["count"] * abs(r["observed"]-r["predicted"]) for r in rows) / len(y)


def probability_metrics(y, p, pred):
    """Pool beats. Weights affect classification metrics only. S AP is undefined without S."""
    p = validate_proba(p, len(y), 4)
    top, ece = reliability(y, p)
    s, ece_s = reliability(y, p, 1)
    return dict(**ecg_metrics(y, pred), log_loss=float(log_loss(y, p, labels=[0, 1, 2, 3])),
                brier=brier_score_multiclass(y, p), ece=ece, ece_s=ece_s,
                ap_s=float(average_precision_score(y == 1, p[:, 1])) if (y == 1).any() else None,
                reliability=top, reliability_s=s)


def _mean_metrics(rows):
    result = {}
    for key, value in rows[0].items():
        if isinstance(value, dict):
            result[key] = _mean_metrics([r[key] for r in rows])
        elif not isinstance(value, list):
            valid = [r[key] for r in rows if r[key] is not None]
            result[key] = float(np.mean(valid)) if valid else None
    return result


def nested_calibration_cv(model_factory, X, y, metadata, *, feature_factory=None,
                          labels=(0, 1, 2, 3), outer_splits=5, inner_splits=3, seed=42,
                          methods=("raw", "temperature", "sigmoid"), f_weights=(1., 0.),
                          fixed_outer=None, progress=None):
    """Fit one fixed base per split. Calibrate inner OOF scores, then refit once.

    labels specifies the four ECG labels in N/S/V/F order. Only outer predictions
    estimate performance. The second returned object contains local row-level
    evidence, including inner OOF probabilities in outer-training row order.
    """
    t0 = time.perf_counter()
    labels = class_order(labels)
    y = np.asarray(y)
    if len(labels) != 4 or y.ndim != 1 or not set(y).issubset(labels):
        raise ValueError("Provide four explicit ECG labels in N,S,V,F order")
    if len(set(methods)) != len(methods) or not methods:
        raise ValueError("Expected distinct calibration methods")
    if any(m not in ("raw", "sigmoid", "temperature", "isotonic") for m in methods):
        raise ValueError("Unknown calibration method")
    if len(set(f_weights)) != len(f_weights):
        raise ValueError("Duplicate F weights")
    if f_weights and "sigmoid" not in methods:
        raise ValueError("Decision selection requires sigmoid calibration")
    idx = {c: i for i, c in enumerate(labels)}
    encoded = np.array([idx[c] for c in y])
    g, records = metadata.subject_ids, metadata.record_ids
    metadata.validate_alignment(X, y, records)
    for record in np.unique(records):
        if len(np.unique(g[records == record])) != 1:
            raise ValueError(f"Ambiguous subject for recording {record}")
    splits = grouped_splits(y, g, outer_splits, seed, fixed_outer)
    folds = []
    arrays = dict(sample_ids=metadata.sample_ids, subject_ids=g, record_ids=records,
                  targets=encoded, outer_fold=np.full(len(y), -1))
    probabilities = {m: np.empty((len(y), 4)) for m in methods}
    decisions = {}
    method_for = {}

    def fit(tr):
        model = model_factory()
        features = feature_factory() if feature_factory else None
        fit_partition(model, features, X[tr], y[tr], records[tr], g[tr])
        return model, features

    def predict(model, features, va):
        x = X[va]
        if features is not None:
            x = features.transform(x, records[va])
        return model_proba(model, x, labels)

    for fold, (tr, va) in enumerate(splits):
        start = time.perf_counter()
        info = split_info(g, tr, va)
        info.update(fold=fold, inner=[], weights={}, calibration={}, metrics={})
        oof = np.empty((len(tr), len(labels)))
        membership = np.full(len(tr), -1)
        for j, (a, b) in enumerate(grouped_splits(y[tr], g[tr], inner_splits, seed + 100 + fold)):
            train, test = tr[a], tr[b]
            trace = split_info(g, train, test)
            audit_dependencies(g[va], [trace["train_subjects"], trace["validation_subjects"]])
            model, fe = fit(train)
            oof[b] = predict(model, fe, test)
            membership[b] = j
            trace["validation"] = getattr(model, "validation_info_", None)
            info["inner"].append(trace)
            del model, fe
        if np.any(membership < 0):
            raise ValueError("Missing inner OOF rows")
        arrays[f"inner_rows_{fold}"] = tr
        arrays[f"inner_fold_{fold}"] = membership
        arrays[f"inner_proba_{fold}"] = oof
        info["inner_coverage"] = len(tr)
        maps = {}
        for method in methods:
            if method == "raw":
                continue
            mapping = CalibrationMap(method).fit(oof, encoded[tr])
            maps[method] = mapping
            info["calibration"][method] = mapping.parameters()
            if method == "sigmoid":
                training_scores = mapping.transform(oof)
                for f in f_weights:
                    key = "sigmoid_f0_historical" if f == 0 else f"sigmoid_f{f:g}"
                    info["weights"][key] = select_weights(encoded[tr], training_scores, f)
        model, fe = fit(tr)
        info["validation"] = getattr(model, "validation_info_", None)
        info["n_iter"] = getattr(model, "n_iter_", None)
        info["training_seconds"] = time.perf_counter() - start
        raw = predict(model, fe, va)
        del model, fe
        arrays["outer_fold"][va] = fold
        for method in methods:
            p = raw if method == "raw" else maps[method].transform(raw)
            probabilities[method][va] = p
            rules = {method: [1.] * 4}
            if method == "sigmoid":
                rules.update(info["weights"])
            for name, weights in rules.items():
                method_for[name] = method
                pred = weighted_decision_indices(p, weights)
                if name not in decisions:
                    decisions[name] = np.empty(len(y), dtype=int)
                decisions[name][va] = pred
                info["metrics"][name] = probability_metrics(encoded[va], p, pred)
        folds.append(info)
        if progress is not None:
            progress(fold, time.perf_counter() - start)

    results = {}
    for name, pred in decisions.items():
        method = method_for[name]
        arrays["pred_" + name] = pred
        arrays["proba_" + method] = probabilities[method]
        results[name] = dict(probability_source=method,
                             pooled=probability_metrics(encoded, probabilities[method], pred),
                             mean_fold=_mean_metrics([f["metrics"][name] for f in folds]))
    report = dict(folds=folds, methods=results, n_samples=len(y), n_subjects=len(np.unique(g)),
                  training_seconds=sum(f["training_seconds"] for f in folds),
                  elapsed_seconds=time.perf_counter()-t0)
    return json_metadata(report), arrays
