"""Select ECG per-class decision weights using patient-grouped CV on DS1 only.

This script loads only DS1. Historical DS2 exposure influenced the decision
to fix the fusion weight at zero before this search. Record 208 accounts
for about 90% of the 414 DS1 fusion beats.
"""
from copy import deepcopy
import json
from uuid import uuid4
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import MITBIHDataset  # noqa: E402
from biomed.datasets.mitbih import DS1, DS2, subject_ids_for  # noqa: E402
from biomed.evaluation import (compute_metrics,  # noqa: E402
                               out_of_fold_proba_multiclass)
from biomed.evaluation.probabilities import validate_proba  # noqa: E402
from biomed.features import ECGBeatFeatures  # noqa: E402
from biomed.models import build_model  # noqa: E402
from biomed.models.weighted import UnsupportedDecisionError, weighted_decision_indices  # noqa: E402

LABELS = [0, 1, 2, 3]       # N, S, V, F
MACRO_LABELS = [0, 1, 2]    # N, S, V (F excluded by design)

# N weight is fixed at 1.0 as the scale reference because argmax(p * w) is
# invariant to positive scalar multiplication of all weights.
WEIGHT_GRID_N = [1.0]
WEIGHT_GRID_S = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
WEIGHT_GRID_V = [0.5, 0.75, 1.0, 1.5, 2.0]
WEIGHT_F = 0.0

F_WEIGHT_RATIONALE = (
    "Prior DS2 exposure influenced this decision. Class F makes up <1% of DS1 "
    "beats (414/50,969) and ~90% of DS1 F beats come from a single patient "
    "(record 208), limiting evidence for generalization to new subjects."
)


def build_weight_grid(n_weights=WEIGHT_GRID_N, s_weights=WEIGHT_GRID_S,
                      v_weights=WEIGHT_GRID_V, f_weight=WEIGHT_F):
    """Build the explicit grid of 4-class decision weights [N, S, V, F]."""
    return [
        [float(wn), float(ws), float(wv), float(f_weight)]
        for wn in n_weights
        for ws in s_weights
        for wv in v_weights
    ]


def score_weight_grid(y, proba, grid, labels=LABELS,
                      macro_labels=MACRO_LABELS):
    """Evaluate every weight vector in grid on OOF probabilities.

    Returns (best_weights, best_macro_f1, scores) maximizing unrounded
    macro_f1 over macro_labels with strict '>' in grid order. Record any
    unsupported candidates as exclusions, preserving the full population.
    """
    y_arr = np.asarray(y)
    proba_arr = validate_proba(proba, len(y_arr), len(labels))
    best_weights = None
    best_macro_f1 = -1.0
    scores = []

    for weights in grid:
        w = np.asarray(weights, dtype=float)
        try:
            pred = np.asarray(labels)[weighted_decision_indices(proba_arr, w)]
        except UnsupportedDecisionError as exc:
            scores.append({"weights": w.tolist(), "excluded": True, "reason": str(exc)})
            continue
        metrics = compute_metrics(
            y_arr, pred, task="multiclass",
            labels=labels, macro_labels=macro_labels,
        )
        raw_macro_f1 = float(metrics["macro_f1"])
        if raw_macro_f1 > best_macro_f1:
            best_macro_f1 = raw_macro_f1
            best_weights = [float(x) for x in weights]
        scores.append({
            "weights": [float(x) for x in weights],
            "macro_f1": round(raw_macro_f1, 4),
            "f1_0": round(float(metrics["f1_0"]), 4),
            "f1_1": round(float(metrics["f1_1"]), 4),
            "f1_2": round(float(metrics["f1_2"]), 4),
            "f1_3": round(float(metrics["f1_3"]), 4),
        })

    if best_weights is None:
        raise UnsupportedDecisionError("No candidate supports every evaluation row")
    return best_weights, best_macro_f1, scores


def select_ecg_weights(dataset=None, features=None, model_factory=None,
                       grid=None, n_splits=5, seed=42,
                       output_path=None):
    """Select ECG decision weights on DS1 out-of-fold predictions only."""
    if dataset is None:
        dataset = MITBIHDataset(subset="DS1", use_cache=False)
    if features is None:
        features = ECGBeatFeatures()
    model_name = "ecg_rf" if model_factory is None else "custom_factory"
    if model_factory is None:
        def model_factory():
            return build_model("ecg_rf", {"random_state": seed, "n_jobs": 1})
    if grid is None:
        grid = build_weight_grid()

    X, y, groups = dataset.load()
    if groups is None:
        raise ValueError("Patient groups are required for DS1 weight selection.")
    loaded_groups = sorted(set(map(str, groups)))
    ds2_overlap = sorted(set(loaded_groups) & set(DS2))
    if ds2_overlap:
        raise ValueError(
            f"DS2 records found in weight selection data: {ds2_overlap}"
        )
    if not set(loaded_groups) <= set(DS1):
        unexpected = sorted(set(loaded_groups) - set(DS1))
        raise ValueError(
            f"Non-DS1 records found in default DS1 selection: {unexpected}"
        )

    proba = out_of_fold_proba_multiclass(
        model_factory, X, y, groups=subject_ids_for(groups),
        feature_factory=lambda: deepcopy(features), feature_groups=groups,
        n_splits=n_splits, seed=seed, labels=LABELS,
    )
    best_weights, best_macro_f1, scores = score_weight_grid(y, proba, grid)

    payload = {
        "interpretation": "DS1 training objective only. Historical F=0 used prior DS2 evidence.",
        "dataset_subset": "DS1",
        "ds1_groups": loaded_groups,
        "model": model_name,
        "n_splits": int(n_splits),
        "seed": int(seed),
        "labels": LABELS,
        "macro_labels": MACRO_LABELS,
        "f_weight_rationale": F_WEIGHT_RATIONALE,
        "grid": [list(map(float, w)) for w in grid],
        "best_weights": best_weights,
        "best_macro_f1": round(float(best_macro_f1), 4),
        "scores": scores,
    }
    out = (Path(output_path) if output_path else ROOT / "outputs" / "part1b"
           / f"weights_{uuid4().hex}" / "ecg_weights_ds1.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print("Saved grid search results to", out)
    return payload


def main():
    result = select_ecg_weights()
    print(f"Selected DS1 OOF weights (seed={result['seed']}): {result['best_weights']}")
    print(f"Best DS1 OOF macro_f1 [N, S, V]: {result['best_macro_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
