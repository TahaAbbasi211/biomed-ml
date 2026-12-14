"""Evaluate Bonn EEG seizure detection across intracranial interictal vs. ictal subsets."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import BonnEEGDataset  # noqa: E402
from biomed.datasets.eeg_bonn import SET_TO_LABEL  # noqa: E402
from biomed.evaluation import cross_validate, out_of_fold_proba  # noqa: E402
from biomed.explain import cv_permutation_importance  # noqa: E402
from biomed.features import (  # noqa: E402
    BandPowerFeatures,
    CombinedFeatures,
    EEGComplexityFeatures,
    SignalWaveformFeatures,
    StatsFeatures,
)
from biomed.models import build_model  # noqa: E402

TASKS = [
    {
        "key": "all_5sets",
        "sets": ("S", "F", "N", "O", "Z"),
        "label": "All 5 sets (S vs F,N,O,Z)",
        "short_label": "All 5 sets\n(S vs F,N,O,Z)",
    },
    {
        "key": "interictal_vs_ictal",
        "sets": ("S", "F", "N"),
        "label": "Interictal vs Ictal (S vs F,N)",
        "short_label": "Interictal vs Ictal\n(S vs F,N)",
    },
    {
        "key": "focal_vs_ictal",
        "sets": ("S", "F"),
        "label": "Focal Interictal vs Ictal (S vs F)",
        "short_label": "Focal vs Ictal\n(S vs F)",
    },
]


def _normalize_sets(sets):
    if not sets:
        raise ValueError("sets must be non-empty.")
    normalized = [str(s).strip().upper() for s in sets]
    unknown = [s for s in normalized if s not in SET_TO_LABEL]
    if unknown:
        raise ValueError(
            f"Unknown Bonn EEG set(s) {unknown}. Valid sets: {', '.join(SET_TO_LABEL)}."
        )
    requested = set(normalized)
    return tuple(k for k in SET_TO_LABEL if k in requested)


def filter_by_sets(X, y, groups, sets):
    """Filter EEG arrays (X, y, groups) to the requested Bonn sets, preserving order."""
    canonical = _normalize_sets(sets)
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    g_arr = np.asarray(groups)
    if not (len(X_arr) == len(y_arr) == len(g_arr)):
        raise ValueError(
            f"Length mismatch: X={len(X_arr)}, y={len(y_arr)}, groups={len(g_arr)}."
        )
    labels = [SET_TO_LABEL[s] for s in canonical]
    mask = np.isin(y_arr, labels)
    if not np.any(mask):
        raise ValueError(f"No samples matched requested sets {canonical}.")
    return X_arr[mask], y_arr[mask], g_arr[mask]


def compute_per_set_oof_rates(model_factory, F, y, groups, sets,
                              positive_label=1, n_splits=5, seed=42):
    """Compute out-of-fold P(pred=seizure) broken down by each Bonn set."""
    canonical = _normalize_sets(sets)
    y_arr = np.asarray(y)
    target = (y_arr == int(positive_label)).astype(int)
    proba = out_of_fold_proba(
        model_factory, F, target, groups=groups, n_splits=n_splits, seed=seed
    )
    pred = (proba >= 0.5).astype(int)

    by_set = {}
    for set_name in canonical:
        lbl = SET_TO_LABEL[set_name]
        mask = y_arr == lbl
        n_total = int(mask.sum())
        n_pred = int(pred[mask].sum()) if n_total > 0 else 0
        rate = round(float(n_pred / n_total), 6) if n_total > 0 else 0.0
        by_set[set_name] = {
            "label": int(lbl),
            "n_total": n_total,
            "n_pred_seizure": n_pred,
            "pred_seizure_rate": rate,
        }

    pos_mask = target == 1
    neg_mask = target == 0
    return {
        "n_samples": int(len(y_arr)),
        "n_seizure": int(pos_mask.sum()),
        "n_non_seizure": int(neg_mask.sum()),
        "sensitivity": round(float(pred[pos_mask].mean()), 6) if pos_mask.any() else 0.0,
        "fpr_overall": round(float(pred[neg_mask].mean()), 6) if neg_mask.any() else 0.0,
        "by_set": by_set,
    }


def _summarize_folds(folds):
    skip = {"repeat", "fold", "n_train", "n_test"}
    cols = [c for c in folds.columns if c not in skip]
    means = folds[cols].mean().round(4).to_dict()
    stds = folds[cols].std().round(4).to_dict()
    summary = {k: float(v) for k, v in means.items()}
    if len(folds) > 1:
        for c in cols:
            summary[f"{c}_std"] = float(stds[c])
    return summary


def _format_top_features(df, top_n):
    rows = []
    for _, row in df.head(int(top_n)).iterrows():
        rows.append({
            "feature": str(row["feature"]),
            "mean": round(float(row["mean"]), 6),
            "std": round(float(row["std"]), 6),
        })
    return rows


def evaluate_eeg_interictal(X, y, groups, n_splits=5, seed=42, include_cnn=True,
                            n_repeats=5, top_n=15, include_importance=True):
    """Run grouped CV benchmarks, per-set OOF FP breakdown, and held-out importance."""
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    g_arr = np.asarray(groups)

    fe_21 = CombinedFeatures([
        StatsFeatures(),
        BandPowerFeatures(fs=173.61, nperseg=128),
    ])
    comp_fe = EEGComplexityFeatures(fs=173.61, nperseg=128)
    fe_28 = CombinedFeatures([
        StatsFeatures(),
        BandPowerFeatures(fs=173.61, nperseg=128),
        comp_fe,
    ])

    F_21 = fe_21.transform(X_arr, g_arr)
    F_28 = fe_28.transform(X_arr, g_arr)

    tabular_specs = [
        ("logreg_21", "logreg", {}, F_21, 21, "Logistic regression (21)"),
        ("rf_21", "random_forest", {}, F_21, 21, "Random forest (21)"),
        ("hist_gb_21", "hist_gb", {"class_weight": "balanced"}, F_21, 21, "HistGB balanced (21)"),
        ("rf_28", "random_forest", {}, F_28, 28, "Random forest (28 +complexity)"),
        ("hist_gb_28", "hist_gb", {"class_weight": "balanced"}, F_28, 28, "HistGB balanced (28 +complexity)"),
    ]

    has_torch = importlib.util.find_spec("torch") is not None
    cnn_params = {
        "epochs": 15,
        "batch_size": 128,
        "lr": 0.0015,
        "stem_stride": 2,
        "patience": 4,
    }

    task_results = {}
    for spec in TASKS:
        canonical = _normalize_sets(spec["sets"])
        labels = [SET_TO_LABEL[s] for s in canonical]
        mask = np.isin(y_arr, labels)
        if not np.any(mask):
            raise ValueError(f"No samples found for task '{spec['key']}' (sets={canonical}).")

        X_t = X_arr[mask]
        y_t = y_arr[mask]
        g_t = g_arr[mask]
        target_t = (y_t == 1).astype(int)

        models_out = {}
        for mkey, model_name, mparams, F_full, n_feat, display_name in tabular_specs:
            F_t = F_full[mask]
            folds = cross_validate(
                lambda mn=model_name, mp=mparams: build_model(mn, mp),
                F_t,
                target_t,
                g_t,
                n_splits=n_splits,
                seed=seed,
                grouped=True,
            )
            models_out[mkey] = {
                "status": "ok",
                "display_name": display_name,
                "model": model_name,
                "n_features": int(n_feat),
                "metrics": _summarize_folds(folds),
            }

        if include_cnn and has_torch:
            cnn_folds = cross_validate(
                lambda: build_model("cnn1d", cnn_params),
                X_t,
                target_t,
                g_t,
                n_splits=n_splits,
                seed=seed,
                grouped=True,
                feature_factory=lambda: SignalWaveformFeatures(normalize="fold"),
            )
            models_out["cnn1d"] = {
                "status": "ok",
                "display_name": "1D CNN (waveform)",
                "model": "cnn1d",
                "n_features": int(X_t.shape[1]),
                "metrics": _summarize_folds(cnn_folds),
            }
        else:
            reason = "Disabled via --no-cnn" if not include_cnn else "PyTorch not installed"
            models_out["cnn1d"] = {
                "status": "skipped",
                "display_name": "1D CNN (waveform)",
                "model": "cnn1d",
                "reason": reason,
            }

        task_results[spec["key"]] = {
            "label": spec["label"],
            "short_label": spec["short_label"],
            "sets": list(canonical),
            "n_samples": int(len(y_t)),
            "n_recordings": int(len(np.unique(g_t))),
            "positive_rate": round(float(target_t.mean()), 4),
            "models": models_out,
        }

    # Out-of-fold per-set false-positive / detection rates (RF 21 vs RF 28)
    oof_specs = [
        ("all_5sets_rf_21", ("S", "F", "N", "O", "Z"), F_21),
        ("interictal_rf_21", ("S", "F", "N"), F_21),
        ("interictal_rf_28", ("S", "F", "N"), F_28),
        ("focal_rf_21", ("S", "F"), F_21),
        ("focal_rf_28", ("S", "F"), F_28),
    ]
    oof_rates = {}
    for rate_key, rate_sets, F_full in oof_specs:
        labels = [SET_TO_LABEL[s] for s in rate_sets]
        mask = np.isin(y_arr, labels)
        oof_rates[rate_key] = compute_per_set_oof_rates(
            lambda: build_model("random_forest"),
            F_full[mask],
            y_arr[mask],
            g_arr[mask],
            sets=rate_sets,
            positive_label=1,
            n_splits=n_splits,
            seed=seed,
        )

    # Held-out 5-fold permutation importance on S vs {F, N} (never trained demo model)
    importance_out = {
        "complexity_features": list(comp_fe.feature_names),
    }
    if include_importance:
        mask_fn = np.isin(y_arr, [SET_TO_LABEL[s] for s in ("S", "F", "N")])
        target_fn = (y_arr[mask_fn] == 1).astype(int)
        g_fn = g_arr[mask_fn]

        imp_21 = cv_permutation_importance(
            lambda: build_model("random_forest"),
            F_21[mask_fn],
            target_fn,
            list(fe_21.feature_names),
            groups=g_fn,
            n_splits=n_splits,
            seed=seed,
            grouped=True,
            scoring="f1",
            n_repeats=n_repeats,
            random_state=seed,
            n_jobs=1,
        )
        imp_28 = cv_permutation_importance(
            lambda: build_model("random_forest"),
            F_28[mask_fn],
            target_fn,
            list(fe_28.feature_names),
            groups=g_fn,
            n_splits=n_splits,
            seed=seed,
            grouped=True,
            scoring="f1",
            n_repeats=n_repeats,
            random_state=seed,
            n_jobs=1,
        )
        importance_out["interictal_rf_21"] = {
            "n_samples": int(mask_fn.sum()),
            "n_features": 21,
            "scoring": "f1",
            "n_repeats": int(n_repeats),
            "top_features": _format_top_features(imp_21, top_n),
        }
        importance_out["interictal_rf_28"] = {
            "n_samples": int(mask_fn.sum()),
            "n_features": 28,
            "scoring": "f1",
            "n_repeats": int(n_repeats),
            "top_features": _format_top_features(imp_28, top_n),
        }

    return {
        "seed": int(seed),
        "n_splits": int(n_splits),
        "grouped": True,
        "tasks": task_results,
        "per_set_oof_rates": oof_rates,
        "heldout_importance": importance_out,
    }


def _plot_importance_panel(ax, rows, title, complexity_names, top_n=8, highlight=False):
    sub = list(rows[: int(top_n)])[::-1]
    y_pos = np.arange(len(sub))
    means = [float(r["mean"]) for r in sub]
    stds = [float(r["std"]) for r in sub]
    names = [str(r["feature"]) for r in sub]
    if highlight:
        colors = [
            "#d97706" if n in complexity_names else "#2b6cb0"
            for n in names
        ]
    else:
        colors = ["#2b6cb0" if v >= 0 else "#a0aec0" for v in means]

    ax.barh(y_pos, means, xerr=stds, capsize=3, color=colors, alpha=0.9)
    ax.axvline(0.0, color="#4a5568", linewidth=0.9, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Held-out F1 drop (5-fold grouped CV, mean ± std)", fontsize=9)
    ax.set_title(title, fontsize=10.5, pad=8)
    ax.grid(axis="x", alpha=0.3)
    if highlight:
        ax.legend(
            handles=[
                Patch(facecolor="#d97706", label="New complexity feature"),
                Patch(facecolor="#2b6cb0", label="Base feature"),
            ],
            loc="lower right",
            fontsize=8.5,
            framealpha=0.92,
        )


def plot_interictal_analysis(summary, path):
    """Render 2x2 summary figure covering difficulty shift, per-set FP, and importance."""
    fig = Figure(figsize=(13.5, 9.2))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    # Panel A (Top-Left): Seizure F1 across task difficulties
    ax_a = axes[0, 0]
    task_keys = ["all_5sets", "interictal_vs_ictal", "focal_vs_ictal"]
    x_labels = [summary["tasks"][k]["short_label"] for k in task_keys]
    series_specs = [
        ("logreg_21", "LogReg (21)", "#718096"),
        ("rf_21", "RF (21)", "#2b6cb0"),
        ("rf_28", "RF (28 +comp)", "#d97706"),
        ("hist_gb_28", "HistGB (28 +comp)", "#2f855a"),
    ]
    if all(
        summary["tasks"][k]["models"].get("cnn1d", {}).get("status") == "ok"
        for k in task_keys
    ):
        series_specs.append(("cnn1d", "1D CNN", "#805ad5"))

    x = np.arange(len(task_keys))
    n_series = len(series_specs)
    width = 0.78 / n_series
    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * width
    all_vals = []
    for idx, (mkey, label, color) in enumerate(series_specs):
        means = [summary["tasks"][k]["models"][mkey]["metrics"]["f1"] for k in task_keys]
        stds = [
            summary["tasks"][k]["models"][mkey]["metrics"].get("f1_std", 0.0)
            for k in task_keys
        ]
        all_vals.extend([m - s for m, s in zip(means, stds)])
        ax_a.bar(
            x + offsets[idx],
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=2.5,
            color=color,
            alpha=0.9,
            label=label,
        )
    y_min = max(0.0, min(0.84, (min(all_vals) - 0.04) if all_vals else 0.0))
    ax_a.set_ylim(y_min, 1.02)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(x_labels, fontsize=9)
    ax_a.set_ylabel("Seizure F1 (mean ± fold std)", fontsize=9.5)
    ax_a.set_title("A. Seizure F1 across task difficulties (5-fold grouped CV)", fontsize=10.5, pad=40)
    ax_a.grid(axis="y", alpha=0.3)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(3, n_series),
        fontsize=8,
        frameon=False,
    )

    # Panel B (Top-Right): Out-of-fold false-positive rate (%) by Bonn non-seizure set
    ax_b = axes[0, 1]
    neg_sets = ["Z", "O", "N", "F"]
    neg_labels = [
        "Z\n(Healthy\neyes open)",
        "O\n(Healthy\neyes closed)",
        "N\n(Hippocampus\ninterictal)",
        "F\n(Epileptogenic\ninterictal)",
    ]
    rate_cfg = [
        ("all_5sets_rf_21", "All 5 sets RF (21)", "#718096", (0, 1, 2, 3)),
        ("interictal_rf_21", "S vs {F,N} RF (21)", "#2b6cb0", (2, 3)),
        ("interictal_rf_28", "S vs {F,N} RF (28 +comp)", "#d97706", (2, 3)),
    ]
    xb = np.arange(len(neg_sets))
    wb = 0.25
    max_pct = 1.0
    for s_idx, (rkey, rlabel, rcolor, active_idx) in enumerate(rate_cfg):
        by_set = summary["per_set_oof_rates"][rkey]["by_set"]
        pos_x = [xb[i] + (s_idx - 1) * wb for i in active_idx]
        vals = [100.0 * float(by_set[neg_sets[i]]["pred_seizure_rate"]) for i in active_idx]
        if vals:
            max_pct = max(max_pct, max(vals))
        bars = ax_b.bar(pos_x, vals, width=wb * 0.9, color=rcolor, alpha=0.9, label=rlabel)
        for bar, val in zip(bars, vals):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.12,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax_b.set_ylim(0.0, max_pct * 1.28 + 0.6)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(neg_labels, fontsize=8.5)
    ax_b.set_ylabel("False-positive rate: P(pred = seizure) [%]", fontsize=9.5)
    ax_b.set_title("B. Where false alarms happen (out-of-fold RF by Bonn set)", fontsize=10.5, pad=8)
    ax_b.grid(axis="y", alpha=0.3)
    ax_b.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    # Panels C & D (Bottom row): Held-out permutation importance on S vs {F, N}
    imp = summary.get("heldout_importance", {})
    comp_names = set(imp.get("complexity_features", []))
    if "interictal_rf_21" in imp:
        _plot_importance_panel(
            axes[1, 0],
            imp["interictal_rf_21"]["top_features"],
            "C. Held-out importance on S vs {F,N}: RF (21 base)",
            comp_names,
            top_n=8,
            highlight=False,
        )
    else:
        axes[1, 0].set_visible(False)

    if "interictal_rf_28" in imp:
        _plot_importance_panel(
            axes[1, 1],
            imp["interictal_rf_28"]["top_features"],
            "D. Held-out importance on S vs {F,N}: RF (28 +complexity)",
            comp_names,
            top_n=8,
            highlight=True,
        )
    else:
        axes[1, 1].set_visible(False)

    fig.suptitle(
        "Bonn EEG Harder Task Analysis: Intracranial Interictal vs. Ictal",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def _print_summary_tables(summary):
    for task in TASKS:
        info = summary["tasks"][task["key"]]
        print(
            f"\n### {info['label']} "
            f"(n={info['n_samples']}, recordings={info['n_recordings']}, "
            f"pos={100.0 * info['positive_rate']:.1f}%)"
        )
        print("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |")
        print("|---|---|---|---|---|---|")
        for mkey in ("cnn1d", "rf_28", "hist_gb_28", "rf_21", "hist_gb_21", "logreg_21"):
            m = info["models"].get(mkey, {})
            if m.get("status") != "ok":
                print(f"| {m.get('display_name', mkey)} | SKIPPED ({m.get('reason')}) | - | - | - | - |")
                continue
            s = m["metrics"]
            print(
                f"| {m['display_name']} | "
                f"{s['accuracy']:.4f} ± {s['accuracy_std']:.4f} | "
                f"{s['precision']:.4f} ± {s['precision_std']:.4f} | "
                f"{s['recall']:.4f} ± {s['recall_std']:.4f} | "
                f"{s['f1']:.4f} ± {s['f1_std']:.4f} | "
                f"{s['roc_auc']:.4f} ± {s['roc_auc_std']:.4f} |"
            )

    print("\n### Out-of-fold P(pred=seizure) by Bonn set (Random Forest)")
    for rkey, rdata in summary["per_set_oof_rates"].items():
        parts = [
            f"{sname}={100.0 * sinfo['pred_seizure_rate']:.2f}% ({sinfo['n_pred_seizure']}/{sinfo['n_total']})"
            for sname, sinfo in rdata["by_set"].items()
        ]
        print(f"  {rkey:18s}: " + " | ".join(parts))

    imp = summary.get("heldout_importance", {})
    for ikey in ("interictal_rf_21", "interictal_rf_28"):
        if ikey not in imp:
            continue
        print(f"\n### Top 8 held-out features for {ikey} (S vs F,N)")
        for rank, row in enumerate(imp[ikey]["top_features"][:8], start=1):
            print(f"  {rank}. {row['feature']:20s} {row['mean']:.4f} ± {row['std']:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate Bonn EEG models on interictal (F,N) vs ictal (S) tasks."
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--no-cnn", action="store_true")
    args = parser.parse_args(argv)

    try:
        X, y, groups = BonnEEGDataset().load()
    except FileNotFoundError as exc:
        print(f"Skipping interictal EEG evaluation (Bonn raw data unavailable): {exc}")
        return 1

    summary = evaluate_eeg_interictal(
        X,
        y,
        groups,
        n_splits=args.n_splits,
        seed=args.seed,
        include_cnn=not args.no_cnn,
        n_repeats=args.n_repeats,
        top_n=args.top_n,
        include_importance=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "eeg_interictal_summary.json"
    fig_path = args.out_dir / "eeg_interictal_comparison.png"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_interictal_analysis(summary, fig_path)
    _print_summary_tables(summary)
    print(f"\nSaved JSON summary to {json_path}")
    print(f"Saved comparison figure to {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
