"""Nested leave-one-patient-out evaluation of the verified CHB-MIT pilot."""
import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from ..datasets.chbmit_artifacts import checked_flags, load_index
from ..datasets.chbmit_quality import FS, WIDTH, load_verified_features
from ..features.eeg_multichannel import MultiChannelEEGFeatures
from ..models.sklearn_models import build_model
from ._split import fit_model
from .probabilities import positive_proba
from .seizure_events import (
    paired_patient_differences, patient_means, patient_statistics, score_record, summarize,
)

GRID = (0.50, 0.70, 0.85, 0.95, 0.99)
BUDGET = 1.0
FIXED = 0.50


@dataclass(frozen=True)
class Recording:
    """One uninterrupted feature grid. Times use record-local source samples."""
    subject: str
    record: str
    features: np.ndarray
    labels: np.ndarray
    events: tuple

    def __post_init__(self):
        if (not self.subject or not self.record or self.features.ndim != 2
                or not self.features.size or not np.isfinite(self.features).all()
                or self.labels.shape != (len(self.features),)
                or not np.isin(self.labels, [-1, 0, 1]).all()):
            raise ValueError(f"Invalid record or label alignment: {self.record}")


def load_pilot(pilot, quality, quality_sha256):
    """Check cohort, clocks, hashes and row alignment. Flags never enter inference."""
    pilot, quality = Path(pilot), Path(quality)
    plan = json.loads((pilot / "plan.json").read_bytes())
    index = load_index(quality, quality_sha256, plan)
    qc = json.loads((quality / "quality.json").read_bytes())
    raw = (pilot / "features/summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != qc["source_summary_sha256"]:
        raise ValueError("Unexpected feature summary digest")
    summary = json.loads(raw)
    if (summary["features"] != MultiChannelEEGFeatures().feature_names
            or summary["parameters"]["negative_sampling"] is not False
            or summary["channel_order"] != qc["channels"]
            or summary["protocol"] != qc["protocol"]):
        raise ValueError("Unexpected pilot feature configuration")

    previous = {}
    records = []
    for row in index.values():
        key = row["record"]
        case = key.split("/")[0]
        offset = row["case_offset_samples"]
        gap = offset - previous[case] if case in previous else None
        n, tail = divmod(row["file_samples"], WIDTH)
        if ((gap is None and offset != 0) or (gap is not None and gap < 0)
                or gap != row["gap_before_samples"] or not row["reset_at_start"]
                or tail != row["tail_samples"] or n != row["windows"]
                or row["ictal_samples_in_tail"]
                or row["annotation"] != ("exact_pair_match" if row["events"] else "declared_zero")):
            raise ValueError(f"Invalid coverage or annotation: {key}")
        previous[case] = offset + row["file_samples"]
        _, labels, _ = checked_flags(quality, row)
        features, target = load_verified_features(
            pilot / "features" / (Path(key).name + ".npz"),
            {"shard_sha256": row["feature_sha256"]},
            {**row, "intervals_s": [(a / FS, b / FS) for a, b in row["events"]]},
            np.arange(n) * WIDTH,
        )
        if not np.array_equal(labels, target):
            raise ValueError(f"Inconsistent quality and feature labels: {key}")
        records.append(Recording(row["subject"], key, features, labels,
                                 tuple(map(tuple, row["events"]))))
    coverage = {
        "protocol": qc["protocol"], "quality_sha256": quality_sha256,
        "features_sha256": qc["source_summary_sha256"], "features": len(summary["features"]),
        "parameters": summary["parameters"], "records": len(records),
        "subjects": len({r.subject for r in records}), "fs": FS, "window_samples": WIDTH,
        "file_s": sum(r["file_samples"] for r in index.values()) / FS,
        "unscored_tail_s": sum(r["tail_samples"] for r in index.values()) / FS,
        "excluded_gap_s": sum(r["gap_before_samples"] or 0 for r in index.values()) / FS,
        "windows": sum(len(r.labels) for r in records),
        "flagged_windows": sum(r["flagged_windows"] for r in index.values()),
        "guard_windows": sum(int((r.labels == -1).sum()) for r in records),
        "event_s": sum(b - a for r in records for a, b in r.events) / FS,
    }
    return records, coverage


def _predict(train, test, estimator=None):
    subjects = {r.subject for r in train}
    held_out = {r.subject for r in test}
    if not subjects or len(held_out) != 1 or subjects & held_out:
        raise ValueError("Expected one independent held-out patient")
    masks = [r.labels >= 0 for r in train]
    x = np.concatenate([r.features[m] for r, m in zip(train, masks)])
    y = np.concatenate([r.labels[m] for r, m in zip(train, masks)])
    groups = np.repeat([r.subject for r in train], [m.sum() for m in masks])
    if set(groups) != subjects or set(y) != {0, 1}:
        raise ValueError("Training requires both classes and support from every patient")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        if estimator is None:
            model = build_model("logreg")
        else:
            from sklearn.base import clone
            model = clone(estimator)
        model = fit_model(model, x, y, groups)
    return {r.record: positive_proba(model, r.features) for r in test}


def _evaluate(test, scores, threshold):
    return {r.record: score_record(scores[r.record], threshold, r.events) for r in test}


def choose_threshold(table):
    """Meet the patient-mean false-alarm budget if possible, with deterministic ties."""
    feasible = [row for row in table if row["false_per_h"] <= BUDGET]
    if feasible:
        return max(feasible, key=lambda r: (r["sensitivity"], -r["false_per_h"], r["threshold"]))
    return min(table, key=lambda r: (r["false_per_h"], -r["sensitivity"], -r["threshold"]))


def _select(train, estimator=None):
    """Fit fresh pipelines for all inner folds, reusing scores only across thresholds."""
    validation = []
    rows = {t: [] for t in GRID}
    for subject in sorted({r.subject for r in train}):
        fit = [r for r in train if r.subject != subject]
        test = [r for r in train if r.subject == subject]
        scores = _predict(fit, test, estimator)
        validation.append({"train": sorted({r.subject for r in fit}), "test": subject})
        for t in GRID:
            rows[t].append(summarize(_evaluate(test, scores, t).values()))
    table = [{"threshold": t, **patient_means(results)} for t, results in rows.items()]
    if any(row["sensitivity"] is None for row in table):
        raise ValueError("Cannot select a threshold without inner validation events")
    choice = choose_threshold(table)
    return {"inner": validation, "candidates": table, "threshold": choice["threshold"],
            "budget_met": choice["false_per_h"] <= BUDGET}


def outer_fold(records, subject, estimator=None):
    """Freeze threshold from training patients before scoring any held-out record."""
    train = [r for r in records if r.subject != subject]
    test = [r for r in records if r.subject == subject]
    selection = _select(train, estimator)
    scores = _predict(train, test, estimator)
    policies = {}
    for name, threshold in (("fixed", FIXED), ("nested", selection["threshold"])):
        details = _evaluate(test, scores, threshold)
        policies[name] = {"threshold": threshold, "summary": summarize(details.values()),
                          "records": details}
    return {"train": sorted({r.subject for r in train}), "test": subject,
            "selection": selection, "policies": policies}, scores


def evaluate_pilot(records, draws=2000, seed=42, *, estimator=None):
    """Return publication aggregates, private fold audit and complete local OOF scores."""
    subjects = sorted({r.subject for r in records})
    if len(subjects) < 3 or len({r.record for r in records}) != len(records):
        raise ValueError("Nested evaluation requires unique records and at least three subjects")
    folds = []
    scores = {}
    for subject in subjects:
        fold, held_out = outer_fold(records, subject, estimator)
        folds.append(fold)
        scores.update(held_out)
    if set(scores) != {r.record for r in records} or any(
            len(scores[r.record]) != len(r.labels) for r in records):
        raise ValueError("Incomplete OOF timelines")
    report = {
        "model": ("StandardScaler + balanced LogisticRegression(max_iter=1000)"
                  if estimator is None else repr(estimator)),
        "split": "nested leave-one-subject-out", "outer_folds": len(subjects),
        "inner_folds": len(subjects) - 1, "fixed_threshold": FIXED,
        "grid": list(GRID), "inner_patient_mean_false_per_h_budget": BUDGET,
        "budget_infeasible_folds": sum(not f["selection"]["budget_met"] for f in folds),
        "selected_counts": {str(t): sum(f["selection"]["threshold"] == t for f in folds)
                            for t in GRID},
    }
    for policy in ("fixed", "nested"):
        clusters = {f["test"]: list(f["policies"][policy]["records"].values()) for f in folds}
        report[policy] = patient_statistics(clusters, draws, seed)
    report["patient_mean_nested_minus_fixed"] = paired_patient_differences(
        [(f["policies"]["fixed"]["summary"], f["policies"]["nested"]["summary"])
         for f in folds], draws, seed)
    return report, folds, scores
