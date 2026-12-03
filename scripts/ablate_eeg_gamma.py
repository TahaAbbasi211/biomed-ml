"""Ablate EEG gamma band (30-60 Hz vs capped 30-40 Hz vs removed) using grouped CV."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import BonnEEGDataset  # noqa: E402
from biomed.evaluation import cross_validate  # noqa: E402
from biomed.features import (BandPowerFeatures, CombinedFeatures,  # noqa: E402
                             StatsFeatures)
from biomed.models import MODELS  # noqa: E402

VARIANTS = [
    (
        "default_30_60",
        "Default (gamma 30-60 Hz)",
        {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
            "gamma": (30, 60),
        },
    ),
    (
        "gamma_30_40",
        "Gamma capped (30-40 Hz)",
        {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
            "gamma": (30, 40),
        },
    ),
    (
        "no_gamma",
        "No gamma (0.5-30 Hz)",
        {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
        },
    ),
]


def run_gamma_ablation(X, y, groups, models=("random_forest", "logreg"),
                       n_splits=5, seed=42, positive_label=1):
    """Run group-aware CV for each gamma-band variant across models."""
    target = (np.asarray(y) == positive_label).astype(int)
    rows = []
    for model_name in models:
        for key, label, bands in VARIANTS:
            fe = CombinedFeatures([
                StatsFeatures(),
                BandPowerFeatures(fs=173.61, nperseg=128, bands=bands),
            ])
            F = fe.transform(X, groups)
            folds = cross_validate(
                MODELS[model_name], F, target, groups,
                n_splits=n_splits, seed=seed, grouped=True,
            )
            rows.append({
                "model": model_name,
                "variant": key,
                "label": label,
                "n_features": int(F.shape[1]),
                "f1_mean": round(float(folds["f1"].mean()), 4),
                "f1_std": round(float(folds["f1"].std()), 4),
                "roc_auc_mean": round(float(folds["roc_auc"].mean()), 4),
                "roc_auc_std": round(float(folds["roc_auc"].std()), 4),
            })
    return {
        "seed": int(seed),
        "n_splits": int(n_splits),
        "grouped": True,
        "results": rows,
    }


def main():
    X, y, groups = BonnEEGDataset().load()
    payload = run_gamma_ablation(X, y, groups)
    out = ROOT / "outputs" / "eeg_gamma_ablation" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("| Model | Band variant | Features | F1 (mean ± std) | ROC-AUC (mean ± std) |")
    print("|---|---|---:|---|---|")
    for r in payload["results"]:
        print(
            f"| {r['model']} | {r['label']} | {r['n_features']} | "
            f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f} | "
            f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} |"
        )
    print(f"Saved ablation summary to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
