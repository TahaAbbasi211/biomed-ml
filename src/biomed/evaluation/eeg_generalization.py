"""Cross-patient CHB-MIT experiments with a fixed, label-free past-only alternative."""
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from ..features.eeg_multichannel import MultiChannelEEGFeatures
from ..streaming import EEGStream
from .chbmit_events import BUDGET, FIXED, GRID, choose_threshold, evaluate_pilot, load_pilot
from .generalization import PastMedian, calibration, fixed_tree, shift


def sensitivity_constrained_threshold(table):
    """Select solely from one outer fold's training-only candidate summaries.

    The historical budget-first rule remains available for reproduction.
    Never call a fallback a feasible solution, even if it meets one constraint.
    """
    if [r["threshold"] for r in table] != list(GRID):
        raise ValueError("Expected the complete inner threshold grid")
    for r in table:
        for key in ("sensitivity", "false_per_h"):
            v = r[key]
            if (v is None or not np.isfinite(v) or v < 0 or
                    (key == "sensitivity" and v > 1)):
                raise ValueError("Invalid inner operating point")
    eligible = [r for r in table if r["sensitivity"] >= .50]
    if eligible:
        chosen = choose_threshold(eligible)
    else:
        chosen = max(table, key=lambda r: (r["sensitivity"], -r["false_per_h"], r["threshold"]))
        if not chosen["sensitivity"]:
            raise ValueError("No inner candidate detected any event")
    return {"threshold": chosen["threshold"], "floor_met": bool(eligible),
            "budget_met": chosen["false_per_h"] <= BUDGET,
            "inner_sensitivity": chosen["sensitivity"], "inner_false_per_h": chosen["false_per_h"]}


def past_high_scores(scores):
    """Return high/low decisions for one record. Never reinterpret them as probabilities.

    Compare against a prior five-minute reference, excluding the current score.
    Use the fixed gate alone during startup. The next record starts empty.
    """
    p = np.asarray(scores, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid EEG score timeline")
    high = p >= FIXED
    if len(p) > 75:
        previous = np.lib.stride_tricks.sliding_window_view(p[:-1], 75)
        high[75:] &= p[75:] > np.quantile(previous, .95, axis=1)
    return high


def load_snapshot(pilot, quality, quality_sha256, snapshot, snapshot_sha256):
    """Use only the exact feature archives bound to the independently retained digest."""
    records, coverage = load_pilot(pilot, quality, quality_sha256)
    raw = (snapshot / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != snapshot_sha256:
        raise ValueError("Invalid snapshot digest")
    index = json.loads(raw)
    if (index["quality_sha256"] != quality_sha256 or index["schema"] != EEGStream.schema
            or set(index["shards"]) != {r.record for r in records}):
        raise ValueError("Snapshot and quality cohort differ")
    for i, record in enumerate(records):
        payload = (snapshot / (Path(record.record).name + ".npz")).read_bytes()
        if hashlib.sha256(payload).hexdigest() != index["shards"][record.record]:
            raise ValueError("Changed causal shard")
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            x = data["x"]
            if (data["record"].item() != record.record or data["subject"].item() != record.subject
                    or x.shape != record.features.shape
                    or not np.array_equal(data["start"], np.arange(len(x)) * EEGStream.width)):
                raise ValueError("Causal feature alignment failure")
        records[i] = replace(record, features=x)
    return records, coverage


def past_contrast(features):
    """Append a residual against up to 300 seconds of prior complete EEG frames."""
    history = PastMedian(75)
    residual = np.zeros_like(features, dtype=float)
    for i, row in enumerate(features):
        prior = history.update(row)
        if prior is not None:
            residual[i] = row - prior
    return np.column_stack((features, residual))


def distributions(records):
    """Summarize differences without excluding flags or dropping marginal guard rows."""
    names = MultiChannelEEGFeatures().feature_names
    x = np.concatenate([r.features for r in records])
    y = np.concatenate([r.labels for r in records])
    groups = np.repeat([r.subject for r in records], [len(r.labels) for r in records])
    result = {}
    for subject in sorted(set(groups.tolist())):
        test = groups == subject
        result[subject] = {}
        for key, eligible in (("all", np.ones(len(y), bool)), ("background", y == 0),
                              ("ictal", y == 1)):
            result[subject][key] = shift(x[eligible & ~test], x[eligible & test], names)
    return result


def score_profile(records, scores):
    """Labeled-window calibration and event-specific score support after prediction."""
    y = np.concatenate([r.labels for r in records])
    p = np.concatenate([scores[r.record] for r in records])
    valid = y >= 0
    events = []
    for r in records:
        ends = np.arange(1, len(r.labels) + 1) * EEGStream.width
        for start, end in r.events:
            values = scores[r.record][(start <= ends) & (ends < end) & (ends < ends[-1])]
            events.append({"duration_s": (end - start) / EEGStream.fs, "decisions": len(values),
                           "peak": float(values.max()) if len(values) else None,
                           "above_099": int((values >= .99).sum())})
    return {
        "calibration": calibration(y[valid], np.column_stack((1 - p[valid], p[valid]))),
        "background_p50_p95_p99": np.percentile(p[y == 0], [50, 95, 99]).tolist()
        if np.any(y == 0) else None,
        "ictal_p10_p50_p90": np.percentile(p[y == 1], [10, 50, 90]).tolist()
        if np.any(y == 1) else None,
        "events": events,
    }


def run_eeg_arm(records, name):
    """Produce full OOF coverage. Never reuse a fit between outer populations."""
    if name not in ("reference", "tree", "past"):
        raise ValueError("Unknown EEG arm")
    if name == "past":
        records = [replace(r, features=past_contrast(r.features)) for r in records]
    model = fixed_tree(binary=True) if name == "tree" else None
    summary, folds, scores = evaluate_pilot(records, estimator=model)
    summary["calibration"] = score_profile(records, scores)["calibration"]
    for fold in folds:
        test = [r for r in records if r.subject == fold["test"]]
        fold["profile"] = score_profile(test, scores)
    return summary, folds, scores
