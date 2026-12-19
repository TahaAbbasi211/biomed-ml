"""Evaluate patient-wise CHB-MIT seizure detection, LOPO generalization, and leakage."""
import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.data import SignalBatch  # noqa: E402
from biomed.datasets import CHBMITDataset  # noqa: E402
from biomed.evaluation import (  # noqa: E402
    bootstrap_metric_ci,
    compute_metrics,
)
from biomed.evaluation._split import fit_model, prepare_split_features  # noqa: E402
from biomed.evaluation.probabilities import positive_proba  # noqa: E402
from biomed.explain import cv_permutation_importance  # noqa: E402
from biomed.features import (  # noqa: E402
    MultiChannelEEGFeatures,
    SignalWaveformFeatures,
)
from biomed.models import build_model  # noqa: E402


def _run_cv_with_oof(model_factory, X, y, groups, n_splits=5, seed=42,
                     grouped=True, feature_factory=None):
    """Run grouped or ungrouped CV returning `(summary, oof_pred, oof_proba)`."""
    y_arr = np.asarray(y, dtype=int)
    groups_arr = None if groups is None else np.asarray(groups)
    use_grouped = bool(grouped and groups_arr is not None)
    is_batch = isinstance(X, SignalBatch)
    split_target = np.zeros(len(y_arr)) if is_batch else X

    if use_grouped:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(split_target, y_arr, groups_arr)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(split_target, y_arr)

    oof_pred = np.zeros(len(y_arr), dtype=int)
    oof_proba = np.zeros(len(y_arr), dtype=float)
    rows = []
    for tr, te in splits:
        if use_grouped:
            assert set(groups_arr[tr]).isdisjoint(groups_arr[te]), "patient leakage!"
        model = model_factory()
        X_tr, X_te = prepare_split_features(
            feature_factory, X, y_arr, groups_arr, tr, te, model
        )
        g_tr = None if groups_arr is None else groups_arr[tr]
        fit_model(model, X_tr, y_arr[tr], g_tr)
        pred = np.asarray(model.predict(X_te), dtype=int)
        proba = np.asarray(positive_proba(model, X_te), dtype=float)
        oof_pred[te] = pred
        oof_proba[te] = proba
        rows.append(compute_metrics(y_arr[te], pred, proba, task="binary"))

    summary = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        summary[k] = round(float(np.mean(vals)), 4)
        if len(vals) > 1:
            summary[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
    return summary, oof_pred, oof_proba


def _roc_curve_points(y_true, proba, n_grid=101):
    fpr, tpr, _ = roc_curve(y_true, proba)
    grid = np.linspace(0.0, 1.0, n_grid)
    interp_tpr = np.interp(grid, fpr, tpr)
    interp_tpr[0] = 0.0
    interp_tpr[-1] = 1.0
    return {
        "fpr": [round(float(x), 4) for x in grid],
        "tpr": [round(float(x), 4) for x in interp_tpr],
    }


def _evaluate_lopo(model_factory, F, y_arr, g_arr):
    """Run Leave-One-Patient-Out CV across every patient cleanly."""
    per_patient = []
    logo = LeaveOneGroupOut()
    for tr, te in logo.split(F, y_arr, g_arr):
        assert set(g_arr[tr]).isdisjoint(g_arr[te]), "patient leakage in LOPO!"
        pid = str(g_arr[te][0])
        model = model_factory()
        fit_model(model, F[tr], y_arr[tr], g_arr[tr])
        pred = np.asarray(model.predict(F[te]), dtype=int)
        proba = np.asarray(positive_proba(model, F[te]), dtype=float)
        y_te = y_arr[te]
        n_pos = int((y_te == 1).sum())
        n_neg = int((y_te == 0).sum())
        has_both = (n_pos > 0) and (n_neg > 0)
        tp = int(((y_te == 1) & (pred == 1)).sum())
        fp = int(((y_te == 0) & (pred == 1)).sum())
        fn = int(((y_te == 1) & (pred == 0)).sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        acc = float((pred == y_te).mean())
        fpr_val = float(fp / n_neg) if n_neg > 0 else 0.0
        auc_val = round(float(roc_auc_score(y_te, proba)), 4) if has_both else None

        per_patient.append({
            "patient": pid,
            "n_samples": int(len(y_te)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr_val, 4),
            "roc_auc": auc_val,
        })

    per_patient.sort(key=lambda r: r["patient"])
    summary = {}
    for metric in ("accuracy", "precision", "recall", "f1", "fpr", "roc_auc"):
        vals = [r[metric] for r in per_patient if r[metric] is not None]
        if vals:
            summary[metric] = round(float(np.mean(vals)), 4)
            if len(vals) > 1:
                summary[f"{metric}_std"] = round(float(np.std(vals, ddof=1)), 4)
    return {"summary": summary, "per_patient": per_patient}


def evaluate_chbmit(X, y, groups, n_splits=5, seed=42, n_boot=2000, n_repeats=5,
                    include_cnn=True, include_importance=True):
    """Run patient-wise 5-fold CV, LOPO, naive leakage check, and held-out importance."""
    y_arr = np.asarray(y, dtype=int)
    g_arr = np.asarray(groups)

    fe = MultiChannelEEGFeatures(fs=128.0, nperseg=128)
    F = fe.transform(X, g_arr)
    feature_names = list(fe.feature_names)

    # Cohort statistics per patient
    patients = sorted(set(map(str, g_arr)))
    cohort = {}
    for pid in patients:
        m = g_arr.astype(str) == pid
        n_pos = int((y_arr[m] == 1).sum())
        n_neg = int((y_arr[m] == 0).sum())
        cohort[pid] = {
            "n_total": int(m.sum()),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_rate": round(float(n_pos / max(int(m.sum()), 1)), 4),
        }

    # 1. Patient-wise 5-fold CV across 4 model families
    has_torch = importlib.util.find_spec("torch") is not None
    cnn_params = {
        "epochs": 15,
        "batch_size": 128,
        "lr": 0.0015,
        "stem_stride": 2,
        "patience": 4,
    }
    model_specs = [
        ("logreg", "Logistic regression (52 feat)", lambda: build_model("logreg"), F, None),
        ("rf", "Random forest (52 feat)", lambda: build_model("random_forest"), F, None),
        (
            "hist_gb",
            "HistGB balanced (52 feat)",
            lambda: build_model("hist_gb", {"class_weight": "balanced"}),
            F,
            None,
        ),
    ]

    patient_cv = {}
    boot_metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    for mkey, display_name, factory, X_in, fe_fac in model_specs:
        cv_sum, oof_pred, oof_proba = _run_cv_with_oof(
            factory, X_in, y_arr, g_arr, n_splits=n_splits, seed=seed,
            grouped=True, feature_factory=fe_fac,
        )
        patient_cv[mkey] = {
            "status": "ok",
            "display_name": display_name,
            "n_features": int(F.shape[1]),
            "cv_summary": cv_sum,
            "oof_roc_auc": round(float(roc_auc_score(y_arr, oof_proba)), 4),
            "oof_pr_auc": round(float(average_precision_score(y_arr, oof_proba)), 4),
            "bootstrap_ci": bootstrap_metric_ci(
                y_arr, oof_pred, proba=oof_proba, groups=g_arr,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
            "roc_curve": _roc_curve_points(y_arr, oof_proba),
        }

    if include_cnn and has_torch:
        cv_sum, oof_pred, oof_proba = _run_cv_with_oof(
            lambda: build_model("cnn1d", cnn_params),
            X, y_arr, g_arr, n_splits=n_splits, seed=seed,
            grouped=True,
            feature_factory=lambda: SignalWaveformFeatures(normalize="fold"),
        )
        n_sig_ch = X.n_channels if isinstance(X, SignalBatch) else int(X.shape[1])
        patient_cv["cnn1d"] = {
            "status": "ok",
            "display_name": f"1D CNN ({n_sig_ch}ch waveform)",
            "n_features": int(X.total_features if isinstance(X, SignalBatch) else X.shape[1]),
            "cv_summary": cv_sum,
            "oof_roc_auc": round(float(roc_auc_score(y_arr, oof_proba)), 4),
            "oof_pr_auc": round(float(average_precision_score(y_arr, oof_proba)), 4),
            "bootstrap_ci": bootstrap_metric_ci(
                y_arr, oof_pred, proba=oof_proba, groups=g_arr,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
            "roc_curve": _roc_curve_points(y_arr, oof_proba),
        }
    else:
        reason = "Disabled via --no-cnn" if not include_cnn else "PyTorch not installed"
        patient_cv["cnn1d"] = {
            "status": "skipped",
            "display_name": "1D CNN (18ch waveform)",
            "reason": reason,
        }

    # 2. Leakage check: naive ungrouped random split vs patient-wise split
    leakage = {}
    for mkey, factory in [
        ("rf", lambda: build_model("random_forest")),
        ("hist_gb", lambda: build_model("hist_gb", {"class_weight": "balanced"})),
    ]:
        naive_sum, _, _ = _run_cv_with_oof(
            factory, F, y_arr, None, n_splits=n_splits, seed=seed, grouped=False
        )
        pw = patient_cv[mkey]["cv_summary"]
        leakage[mkey] = {
            "patient_wise": pw,
            "naive_random": naive_sum,
            "roc_auc_inflation": round(float(naive_sum["roc_auc"] - pw["roc_auc"]), 4),
            "f1_inflation": round(float(naive_sum["f1"] - pw["f1"]), 4),
        }

    # 3. Leave-One-Patient-Out (LOPO) generalization
    lopo = {
        "rf": _evaluate_lopo(lambda: build_model("random_forest"), F, y_arr, g_arr),
        "hist_gb": _evaluate_lopo(
            lambda: build_model("hist_gb", {"class_weight": "balanced"}), F, y_arr, g_arr
        ),
    }

    # 4. Held-out 5-fold patient-wise permutation importance (RF, scoring=roc_auc)
    importance = []
    if include_importance:
        imp_df = cv_permutation_importance(
            lambda: build_model("random_forest"),
            F, y_arr, feature_names, groups=g_arr,
            n_splits=n_splits, seed=seed, grouped=True,
            scoring="roc_auc", n_repeats=n_repeats, random_state=seed, n_jobs=1,
        )
        for _, row in imp_df.head(15).iterrows():
            importance.append({
                "feature": str(row["feature"]),
                "mean": round(float(row["mean"]), 6),
                "std": round(float(row["std"]), 6),
            })

    return {
        "status": "ok",
        "dataset": "chbmit",
        "n_samples": int(len(y_arr)),
        "n_patients": int(len(patients)),
        "n_pos": int((y_arr == 1).sum()),
        "n_neg": int((y_arr == 0).sum()),
        "positive_rate": round(float(y_arr.mean()), 4),
        "n_features": int(F.shape[1]),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "n_boot": int(n_boot),
        "cohort": cohort,
        "patient_wise_cv": patient_cv,
        "leakage_check": leakage,
        "lopo": lopo,
        "heldout_importance": importance,
    }


def plot_chbmit_analysis(summary, path):
    """Render 2x2 CHB-MIT figure: patient-wise vs leaky CV, LOPO, OOF ROC, and importance."""
    fig = Figure(figsize=(14.0, 9.8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    # Panel A (Top-Left): Patient-wise CV (ROC-AUC & F1 with 95% CIs) vs Naive leaky split
    ax_a = axes[0, 0]
    pw = summary["patient_wise_cv"]
    order = [
        ("logreg", "LogReg\n(52)"),
        ("rf", "RF\n(52)"),
        ("hist_gb", "HistGB\n(52)"),
        ("cnn1d", "1D CNN\n(18ch)"),
    ]
    avail = [(k, lbl) for k, lbl in order if pw.get(k, {}).get("status") == "ok"]
    xa = np.arange(len(avail))
    wa = 0.34
    auc_vals = [pw[k]["bootstrap_ci"]["metrics"]["roc_auc"]["estimate"] for k, _ in avail]
    auc_err_lo = [max(0.0, pw[k]["bootstrap_ci"]["metrics"]["roc_auc"]["estimate"] - pw[k]["bootstrap_ci"]["metrics"]["roc_auc"]["ci_low"]) for k, _ in avail]
    auc_err_hi = [max(0.0, pw[k]["bootstrap_ci"]["metrics"]["roc_auc"]["ci_high"] - pw[k]["bootstrap_ci"]["metrics"]["roc_auc"]["estimate"]) for k, _ in avail]

    f1_vals = [pw[k]["bootstrap_ci"]["metrics"]["f1"]["estimate"] for k, _ in avail]
    f1_err_lo = [max(0.0, pw[k]["bootstrap_ci"]["metrics"]["f1"]["estimate"] - pw[k]["bootstrap_ci"]["metrics"]["f1"]["ci_low"]) for k, _ in avail]
    f1_err_hi = [max(0.0, pw[k]["bootstrap_ci"]["metrics"]["f1"]["ci_high"] - pw[k]["bootstrap_ci"]["metrics"]["f1"]["estimate"]) for k, _ in avail]

    ax_a.bar(
        xa - wa / 2.0, auc_vals, width=wa, yerr=[auc_err_lo, auc_err_hi],
        capsize=3, color="#2b6cb0", alpha=0.9, label="Patient-wise OOF ROC-AUC (95% CI)",
    )
    ax_a.bar(
        xa + wa / 2.0, f1_vals, width=wa, yerr=[f1_err_lo, f1_err_hi],
        capsize=3, color="#d97706", alpha=0.9, label="Patient-wise OOF Seizure F1 (95% CI)",
    )

    leak = summary.get("leakage_check", {})
    naive_drawn = False
    for idx, (mkey, _) in enumerate(avail):
        if mkey in leak:
            n_auc = leak[mkey]["naive_random"]["roc_auc"]
            n_f1 = leak[mkey]["naive_random"]["f1"]
            ax_a.plot(
                xa[idx] - wa / 2.0, n_auc, marker="*", markersize=11,
                color="#1a202c", linestyle="None",
                label="Naive leaky split (RF / HistGB)" if not naive_drawn else None,
            )
            ax_a.plot(
                xa[idx] + wa / 2.0, n_f1, marker="*", markersize=11,
                color="#1a202c", linestyle="None",
            )
            naive_drawn = True

    ax_a.set_ylim(0.0, 1.08)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in avail], fontsize=8.5)
    ax_a.set_ylabel("Score", fontsize=9.5)
    ax_a.set_title("A. Patient-wise 5-fold OOF scores vs. naive split", fontsize=10.5, pad=34)
    ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, fontsize=7.8, frameon=False,
    )
    ax_a.grid(axis="y", alpha=0.3)

    # Panel B (Top-Right): Leave-One-Patient-Out per-patient ROC-AUC
    ax_b = axes[0, 1]
    lopo_rf = summary["lopo"]["rf"]["per_patient"]
    lopo_hgb = summary["lopo"]["hist_gb"]["per_patient"]
    pats = [r["patient"] for r in lopo_rf]
    xb = np.arange(len(pats))
    wb = 0.36
    rf_aucs = [r["roc_auc"] if r["roc_auc"] is not None else 0.0 for r in lopo_rf]
    hgb_aucs = [r["roc_auc"] if r["roc_auc"] is not None else 0.0 for r in lopo_hgb]

    ax_b.bar(xb - wb / 2.0, rf_aucs, width=wb, color="#2b6cb0", alpha=0.9, label="RF (52)")
    ax_b.bar(xb + wb / 2.0, hgb_aucs, width=wb, color="#2f855a", alpha=0.9, label="HistGB (52)")
    rf_mean = summary["lopo"]["rf"]["summary"].get("roc_auc")
    if rf_mean is not None:
        ax_b.axhline(rf_mean, color="#2b6cb0", linestyle="--", linewidth=1.2,
                     label=f"RF mean ({rf_mean:.3f})")
    ax_b.axhline(0.5, color="#a0aec0", linestyle=":", linewidth=1.0)
    ax_b.set_ylim(0.0, 1.08)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(pats, fontsize=8, rotation=25)
    ax_b.set_ylabel("Held-out patient ROC-AUC", fontsize=9.5)
    ax_b.set_title("B. Leave-One-Patient-Out (LOPO) generalization", fontsize=10.5, pad=26)
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=3, fontsize=8, frameon=False,
    )
    ax_b.grid(axis="y", alpha=0.3)

    # Panel C (Bottom-Left): Patient-wise OOF ROC curves
    ax_c = axes[1, 0]
    roc_colors = {"logreg": "#718096", "rf": "#2b6cb0", "hist_gb": "#2f855a", "cnn1d": "#805ad5"}
    roc_names = {"logreg": "LogReg", "rf": "RF", "hist_gb": "HistGB", "cnn1d": "1D CNN"}
    for mkey, _ in avail:
        rc = pw[mkey]["roc_curve"]
        ax_c.plot(
            rc["fpr"], rc["tpr"], color=roc_colors[mkey], linewidth=2.0,
            label=f"{roc_names[mkey]} (AUC={pw[mkey]['oof_roc_auc']:.3f}, AP={pw[mkey]['oof_pr_auc']:.3f})",
        )
    ax_c.plot([0, 1], [0, 1], linestyle="--", color="#a0aec0", linewidth=1.0)
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.02)
    ax_c.set_xlabel("False positive rate", fontsize=9.5)
    ax_c.set_ylabel("True positive rate (sensitivity)", fontsize=9.5)
    ax_c.set_title("C. Patient-wise out-of-fold ROC curves", fontsize=10.5, pad=8)
    ax_c.legend(loc="lower right", fontsize=8, framealpha=0.92)
    ax_c.grid(alpha=0.3)

    # Panel D (Bottom-Right): Held-out patient-wise permutation importance
    ax_d = axes[1, 1]
    imp = summary.get("heldout_importance", [])
    if imp:
        sub = list(imp[:10])[::-1]
        yd = np.arange(len(sub))
        means = [r["mean"] for r in sub]
        stds = [r["std"] for r in sub]
        ax_d.barh(yd, means, xerr=stds, capsize=3, color="#2b6cb0", alpha=0.9)
        ax_d.axvline(0.0, color="#4a5568", linewidth=0.9, linestyle="--")
        ax_d.set_yticks(yd)
        ax_d.set_yticklabels([r["feature"] for r in sub], fontsize=8.5)
        ax_d.set_xlabel("ROC-AUC drop on held-out patients (mean ± fold std)", fontsize=9)
        ax_d.set_title("D. Held-out importance (RF, patient-wise 5-fold CV)", fontsize=10.5, pad=8)
        ax_d.grid(axis="x", alpha=0.3)
    else:
        ax_d.set_visible(False)

    fig.suptitle(
        "Stage E: CHB-MIT Continuous Scalp EEG (Patient-Wise Evaluation)",
        fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def _print_summary(summary):
    print(
        f"\nCHB-MIT Cohort: patients={summary['n_patients']}, "
        f"windows={summary['n_samples']} (pos={summary['n_pos']}, neg={summary['n_neg']}, "
        f"rate={100.0 * summary['positive_rate']:.2f}%)"
    )
    print("\n| Model | Acc | F1 | ROC-AUC (CV) | OOF ROC-AUC [95% CI] | OOF PR-AUC |")
    print("|---|---|---|---|---|---|")
    for k in ("logreg", "rf", "hist_gb", "cnn1d"):
        m = summary["patient_wise_cv"].get(k, {})
        if m.get("status") != "ok":
            print(f"| {m.get('display_name', k)} | SKIPPED | - | - | - | - |")
            continue
        s = m["cv_summary"]
        auc_ci = m["bootstrap_ci"]["metrics"]["roc_auc"]
        print(
            f"| {m['display_name']} | "
            f"{s['accuracy']:.4f} ± {s['accuracy_std']:.4f} | "
            f"{s['f1']:.4f} ± {s['f1_std']:.4f} | "
            f"{s['roc_auc']:.4f} ± {s['roc_auc_std']:.4f} | "
            f"{auc_ci['estimate']:.4f} [{auc_ci['ci_low']:.4f}, {auc_ci['ci_high']:.4f}] | "
            f"{m['oof_pr_auc']:.4f} |"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate patient-wise CHB-MIT seizure detection models."
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--no-cnn", action="store_true")
    args = parser.parse_args(argv)

    try:
        X, y, groups = CHBMITDataset().load()
    except FileNotFoundError as exc:
        print(f"Skipping CHB-MIT evaluation (raw data unavailable): {exc}")
        return 1

    summary = evaluate_chbmit(
        X, y, groups,
        n_splits=args.n_splits,
        seed=args.seed,
        n_boot=args.n_boot,
        n_repeats=args.n_repeats,
        include_cnn=not args.no_cnn,
        include_importance=True,
    )
    del X
    gc.collect()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "chbmit_summary.json"
    fig_path = args.out_dir / "chbmit_analysis.png"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_chbmit_analysis(summary, fig_path)
    _print_summary(summary)
    print(f"\nSaved JSON summary to {json_path}")
    print(f"Saved figure to {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
