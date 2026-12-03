"""Select ECG per-class decision weights using patient-grouped CV on DS1 only.

The MIT-BIH test partition (DS2) is never loaded or inspected here. Fusion
beats (class F, label 3) have weight 0.0 fixed upfront as a design choice: in
DS1 they are < 1% of beats (414 of 50,969) and ~90% come from a single
patient (record 208), so patient-generalizable F classification is not
feasible.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import MITBIHDataset  # noqa: E402
from biomed.datasets.mitbih import DS1, DS2  # noqa: E402
from biomed.evaluation import (compute_metrics,  # noqa: E402
                               out_of_fold_proba_multiclass)
from biomed.features import ECGBeatFeatures  # noqa: E402
from biomed.models import build_model  # noqa: E402

LABELS = [0, 1, 2, 3]       # N, S, V, F
MACRO_LABELS = [0, 1, 2]    # N, S, V (F excluded by design)

# N weight is fixed at 1.0 as the scale reference because argmax(p * w) is
# invariant to positive scalar multiplication of all weights.
WEIGHT_GRID_N = [1.0]
WEIGHT_GRID_S = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
WEIGHT_GRID_V = [0.5, 0.75, 1.0, 1.5, 2.0]
WEIGHT_F = 0.0

F_WEIGHT_RATIONALE = (
    "Design choice made before looking at DS2: class F makes up <1% of DS1 "
    "beats (414/50,969) and ~90% of DS1 F beats come from a single patient "
    "(record 208), making patient-generalizable F prediction infeasible."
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
    macro_f1 over macro_labels with strict '>' in grid order.
    """
    y_arr = np.asarray(y)
    proba_arr = np.asarray(proba, dtype=float)
    best_weights = None
    best_macro_f1 = -1.0
    scores = []

    for weights in grid:
        w = np.asarray(weights, dtype=float)
        pred = (proba_arr * w).argmax(axis=1)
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

    return best_weights, best_macro_f1, scores


def select_ecg_weights(dataset=None, features=None, model_factory=None,
                       grid=None, n_splits=5, seed=42,
                       output_path=ROOT / "outputs" / "ecg_weights_ds1.json"):
    """Select ECG decision weights on DS1 out-of-fold predictions only."""
    use_default_ds1 = dataset is None
    if dataset is None:
        dataset = MITBIHDataset(subset="DS1")
    if features is None:
        features = ECGBeatFeatures()
    if model_factory is None:
        model_factory = lambda: build_model("ecg_rf")  # noqa: E731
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
    if use_default_ds1 and not set(loaded_groups) <= set(DS1):
        unexpected = sorted(set(loaded_groups) - set(DS1))
        raise ValueError(
            f"Non-DS1 records found in default DS1 selection: {unexpected}"
        )

    F = features.transform(X, groups)
    proba = out_of_fold_proba_multiclass(
        model_factory, F, y, groups=groups,
        n_splits=n_splits, seed=seed, labels=LABELS,
    )
    best_weights, best_macro_f1, scores = score_weight_grid(y, proba, grid)

    payload = {
        "dataset_subset": "DS1",
        "ds1_groups": loaded_groups,
        "model": "ecg_rf",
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
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    result = select_ecg_weights()
    out_path = ROOT / "outputs" / "ecg_weights_ds1.json"
    print(f"Selected DS1 OOF weights (seed={result['seed']}): {result['best_weights']}")
    print(f"Best DS1 OOF macro_f1 [N, S, V]: {result['best_macro_f1']:.4f}")
    print(f"Saved grid search results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
