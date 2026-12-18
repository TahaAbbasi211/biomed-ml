"""Tune ECG Class S decision weights and calibration strictly on MIT-BIH DS1.

This script loads DS1 only. Earlier DS2 exposure informed the fixed zero
fusion weight. The historical calibration analysis remains under review.
Evaluates dual-lead vs. single-lead models, group-aware
probability calibration (temperature and Platt sigmoid scaling), and Class S
decision-weight optimization on 5-fold patient-grouped DS1 OOF predictions.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import MITBIHDataset  # noqa: E402
from biomed.datasets.mitbih import DS1, DS2, subject_ids_for  # noqa: E402
from biomed.evaluation import (  # noqa: E402
    compute_metrics,
    out_of_fold_proba_multiclass,
)
from biomed.features import (  # noqa: E402
    CombinedFeatures,
    ECGBeatDualRichFeatures,
    ECGBeatRichFeatures,
    ECGRhythmFeatures,
    SignalWaveformFeatures,
)
from biomed.models import (  # noqa: E402
    apply_temperature_scaling,
    brier_score_multiclass,
    build_model,
    expected_calibration_error,
    fit_temperature_scaling,
)

LABELS = [0, 1, 2, 3]
MACRO_LABELS = [0, 1, 2]
WS_GRID = [0.25, 0.4, 0.5, 0.65, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
WV_GRID = [0.5, 0.75, 1.0, 1.5, 2.0]
WEIGHT_F = 0.0


def _norm_proba(proba, eps=1e-7):
    p = np.clip(np.asarray(proba, dtype=float), eps, 1.0 - eps)
    return p / p.sum(axis=1, keepdims=True)


def validate_ds1_only(groups):
    """Ensure only DS1 groups are used and DS2 records never appear."""
    if groups is None:
        raise ValueError("Patient groups are required for DS1 Stage B tuning.")
    loaded = sorted(set(map(str, groups)))
    ds2_overlap = sorted(set(loaded) & set(DS2))
    if ds2_overlap:
        raise ValueError(
            f"DS2 records found in DS1-only Stage B tuning: {ds2_overlap}"
        )
    return loaded


def _fit_apply_sigmoid_ovr(p_tr, y_tr, p_eval, labels=LABELS):
    l_tr = np.log(_norm_proba(p_tr))
    l_ev = np.log(_norm_proba(p_eval))
    cal_tr = np.zeros((len(p_tr), len(labels)), dtype=float)
    cal_ev = np.zeros((len(p_eval), len(labels)), dtype=float)
    for col, cls in enumerate(labels):
        y_bin = (y_tr == cls).astype(int)
        if len(np.unique(y_bin)) < 2:
            cal_tr[:, col] = p_tr[:, col]
            cal_ev[:, col] = p_eval[:, col]
        else:
            lr = LogisticRegression(C=1e6, max_iter=1000)
            lr.fit(l_tr[:, [col]], y_bin)
            cal_tr[:, col] = lr.predict_proba(l_tr[:, [col]])[:, 1]
            cal_ev[:, col] = lr.predict_proba(l_ev[:, [col]])[:, 1]
    return cal_tr / cal_tr.sum(axis=1, keepdims=True), cal_ev / cal_ev.sum(axis=1, keepdims=True)


def _select_best_weights(y, proba, ws_grid=WS_GRID, wv_grid=WV_GRID):
    best_key = (-1.0, -1.0)
    best_w = [1.0, 1.0, 1.0, WEIGHT_F]
    best_m = None
    for ws in ws_grid:
        for wv in wv_grid:
            w = np.array([1.0, float(ws), float(wv), WEIGHT_F], dtype=float)
            pred = (proba * w).argmax(axis=1)
            m = compute_metrics(
                y, pred, task="multiclass", labels=LABELS, macro_labels=MACRO_LABELS
            )
            key = (float(m["macro_f1"]), float(m["f1_1"]))
            if key > best_key:
                best_key = key
                best_w = [float(x) for x in w]
                best_m = m
    return best_w, best_m


def _proba_metrics(y, proba):
    p = _norm_proba(proba)
    pred = p.argmax(axis=1)
    m = compute_metrics(
        y, pred, task="multiclass", labels=LABELS, macro_labels=MACRO_LABELS
    )
    return {
        "accuracy": round(float(m["accuracy"]), 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "f1_0": round(float(m["f1_0"]), 4),
        "f1_1": round(float(m["f1_1"]), 4),
        "precision_1": round(float(m["precision_1"]), 4),
        "recall_1": round(float(m["recall_1"]), 4),
        "f1_2": round(float(m["f1_2"]), 4),
        "nll": round(float(log_loss(y, p, labels=LABELS)), 4),
        "brier": round(float(brier_score_multiclass(y, p, labels=LABELS)), 4),
        "ece": round(float(expected_calibration_error(y, p)), 4),
        "ece_s": round(float(expected_calibration_error(y, p, class_index=1)), 4),
        "ap_s": round(float(average_precision_score((y == 1).astype(int), p[:, 1])), 4),
    }


def analyze_oof_model(name, y, groups, p_oof, n_splits=5, seed=42):
    """Evaluate raw, nested-calibrated, and weight-tuned metrics on DS1 OOF."""
    y_arr = np.asarray(y)
    g_arr = np.asarray(groups)
    splits = list(
        StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        .split(np.zeros(len(y_arr)), y_arr, g_arr)
    )

    nested_summary = {}
    for method in ("none", "temperature", "sigmoid"):
        nested_p = np.zeros_like(p_oof, dtype=float)
        nested_pred = np.zeros_like(y_arr)
        fold_weights = []
        for tr, te in splits:
            p_tr, y_tr = p_oof[tr], y_arr[tr]
            p_te = p_oof[te]
            if method == "temperature":
                temp = fit_temperature_scaling(p_tr, y_tr)
                p_tr_c = apply_temperature_scaling(p_tr, temp)
                p_te_c = apply_temperature_scaling(p_te, temp)
            elif method == "sigmoid":
                p_tr_c, p_te_c = _fit_apply_sigmoid_ovr(p_tr, y_tr, p_te)
            else:
                p_tr_c, p_te_c = _norm_proba(p_tr), _norm_proba(p_te)

            nested_p[te] = p_te_c
            w_fold, _ = _select_best_weights(y_tr, p_tr_c)
            fold_weights.append(w_fold)
            nested_pred[te] = (p_te_c * np.asarray(w_fold)).argmax(axis=1)

        m_tuned = compute_metrics(
            y_arr, nested_pred, task="multiclass", labels=LABELS, macro_labels=MACRO_LABELS
        )
        nested_summary[method] = {
            "argmax_metrics": _proba_metrics(y_arr, nested_p),
            "tuned_metrics": {
                "accuracy": round(float(m_tuned["accuracy"]), 4),
                "macro_f1": round(float(m_tuned["macro_f1"]), 4),
                "f1_0": round(float(m_tuned["f1_0"]), 4),
                "f1_1": round(float(m_tuned["f1_1"]), 4),
                "precision_1": round(float(m_tuned["precision_1"]), 4),
                "recall_1": round(float(m_tuned["recall_1"]), 4),
                "f1_2": round(float(m_tuned["f1_2"]), 4),
            },
            "fold_weights": fold_weights,
        }

    # Full-DS1 OOF calibration + locked weight selection (never touching DS2)
    _, full_sig_p = _fit_apply_sigmoid_ovr(p_oof, y_arr, p_oof)
    best_w_raw, best_m_raw = _select_best_weights(y_arr, _norm_proba(p_oof))
    best_w_sig, best_m_sig = _select_best_weights(y_arr, full_sig_p)

    return {
        "model": name,
        "raw_oof": _proba_metrics(y_arr, p_oof),
        "full_sigmoid_oof": _proba_metrics(y_arr, full_sig_p),
        "nested_cv": nested_summary,
        "best_weights_raw": best_w_raw,
        "best_raw_oof_tuned": {
            "accuracy": round(float(best_m_raw["accuracy"]), 4),
            "macro_f1": round(float(best_m_raw["macro_f1"]), 4),
            "f1_1": round(float(best_m_raw["f1_1"]), 4),
            "precision_1": round(float(best_m_raw["precision_1"]), 4),
            "recall_1": round(float(best_m_raw["recall_1"]), 4),
        },
        "best_weights_sigmoid": best_w_sig,
        "best_sigmoid_oof_tuned": {
            "accuracy": round(float(best_m_sig["accuracy"]), 4),
            "macro_f1": round(float(best_m_sig["macro_f1"]), 4),
            "f1_1": round(float(best_m_sig["f1_1"]), 4),
            "precision_1": round(float(best_m_sig["precision_1"]), 4),
            "recall_1": round(float(best_m_sig["recall_1"]), 4),
        },
        "_p_raw": _norm_proba(p_oof),
        "_p_sigmoid": full_sig_p,
    }


def plot_calibration_and_pr(model_results, y, out_path):
    """Plot Class S DS1 OOF reliability diagram and Precision-Recall curves."""
    y_s = (np.asarray(y) == 1).astype(int)
    fig = Figure(figsize=(11.5, 4.8))
    FigureCanvasAgg(fig)
    ax_cal = fig.add_subplot(1, 2, 1)
    ax_pr = fig.add_subplot(1, 2, 2)

    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfectly calibrated")
    cal_candidates = [
        ("cnn_single", "Hybrid CNN (single)", "#2b6cb0"),
        ("hist_gb", "HistGB (90 rich)", "#d69e2e"),
    ]
    plotted_cal = False
    for key, label, color in cal_candidates:
        if key not in model_results:
            continue
        plotted_cal = True
        res = model_results[key]
        pt_r, pp_r = calibration_curve(y_s, res["_p_raw"][:, 1], n_bins=10, strategy="uniform")
        pt_c, pp_c = calibration_curve(y_s, res["_p_sigmoid"][:, 1], n_bins=10, strategy="uniform")
        ax_cal.plot(
            pp_r, pt_r, "o--", color=color, alpha=0.65,
            label=f"{label} raw (ECE_S={res['raw_oof']['ece_s']:.3f})",
        )
        ax_cal.plot(
            pp_c, pt_c, "s-", color=color, linewidth=1.8,
            label=f"{label} sigmoid (ECE_S={res['full_sigmoid_oof']['ece_s']:.3f})",
        )
    if not plotted_cal:
        first_k, res = next(iter(model_results.items()))
        pt_r, pp_r = calibration_curve(y_s, res["_p_raw"][:, 1], n_bins=10, strategy="uniform")
        pt_c, pp_c = calibration_curve(y_s, res["_p_sigmoid"][:, 1], n_bins=10, strategy="uniform")
        ax_cal.plot(pp_r, pt_r, "o--", label=f"{first_k} raw")
        ax_cal.plot(pp_c, pt_c, "s-", label=f"{first_k} sigmoid")

    ax_cal.set_title("Class S Reliability Diagram (DS1 OOF)")
    ax_cal.set_xlabel("Mean predicted P(S)")
    ax_cal.set_ylabel("Empirical Class S fraction")
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.02)
    ax_cal.grid(alpha=0.3)
    ax_cal.legend(fontsize=7.5, loc="upper left")

    display_names = {
        "cnn_single": "Hybrid CNN (single 2ch+15RR)",
        "cnn_dual": "Hybrid CNN (dual 4ch+15RR)",
        "hist_gb": "HistGB (single 90 rich)",
        "rf_dual": "ecg_rf (dual 171 rich)",
    }
    for key, res in model_results.items():
        p_s = res["_p_raw"][:, 1]
        prec, rec, _ = precision_recall_curve(y_s, p_s)
        ap = res["raw_oof"]["ap_s"]
        ax_pr.plot(
            rec, prec, linewidth=1.8,
            label=f"{display_names.get(key, key)} (AP={ap:.3f})",
        )
    baseline_rate = float(y_s.mean())
    ax_pr.axhline(
        baseline_rate, color="#718096", linestyle=":", linewidth=1.0,
        label=f"No-skill baseline ({baseline_rate:.3f})",
    )
    ax_pr.set_title("Class S Precision-Recall (DS1 5-fold OOF)")
    ax_pr.set_xlabel("Recall (Class S)")
    ax_pr.set_ylabel("Precision (Class S)")
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.grid(alpha=0.3)
    ax_pr.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("MIT-BIH DS1 Class S Calibration and Precision-Recall Analysis")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def run_ds1_stage_b_tuning(models=("cnn_single", "cnn_dual", "hist_gb", "rf_dual"),
                           n_splits=5, seed=42,
                           dataset=None, dual_dataset=None,
                           out_json=ROOT / "docs" / "ecg_stage_b_ds1.json",
                           out_fig=ROOT / "docs" / "ecg_stage_b_calibration_pr.png"):
    """Run DS1-only 5-fold OOF experiments, calibration, and weight selection."""
    ds_single = MITBIHDataset(subset="DS1", as_batch=True) if dataset is None else dataset
    X_single, y, g = ds_single.load()
    ds1_groups = validate_ds1_only(g)

    need_dual = any(m in ("cnn_dual", "rf_dual") for m in models)
    if need_dual:
        ds_dual = (
            MITBIHDataset(subset="DS1", extra_leads=["secondary"], as_batch=True)
            if dual_dataset is None
            else dual_dataset
        )
        X_dual, y_d, g_d = ds_dual.load()
        if not (np.array_equal(y, y_d) and np.array_equal(g, g_d)):
            raise RuntimeError("Single-lead and dual-lead DS1 datasets do not align.")
    else:
        X_dual = None

    raw_results = {}
    for name in models:
        if name == "cnn_single":
            p = out_of_fold_proba_multiclass(
                lambda: build_model(
                    "cnn1d",
                    {"epochs": 15, "batch_size": 256, "lr": 0.002, "stem_stride": 2, "patience": 4},
                ),
                X_single, y, groups=subject_ids_for(g), n_splits=n_splits, seed=seed, labels=LABELS,
                feature_groups=g, feature_factory=lambda: CombinedFeatures([
                    SignalWaveformFeatures(
                        signal_len=200, center="median", include_group_residual=True, normalize="fold"
                    ),
                    ECGRhythmFeatures(),
                ]),
            )
        elif name == "cnn_dual":
            p = out_of_fold_proba_multiclass(
                lambda: build_model(
                    "cnn1d",
                    {"epochs": 15, "batch_size": 256, "lr": 0.002, "stem_stride": 2, "patience": 4},
                ),
                X_dual, y, groups=subject_ids_for(g), n_splits=n_splits, seed=seed, labels=LABELS,
                feature_groups=g, feature_factory=lambda: CombinedFeatures([
                    SignalWaveformFeatures(
                        signal_len=200, center="median", include_group_residual=True, normalize="fold"
                    ),
                    ECGRhythmFeatures(),
                ]),
            )
        elif name == "hist_gb":
            F_rich = ECGBeatRichFeatures().transform(X_single, g)
            p = out_of_fold_proba_multiclass(
                lambda: build_model("hist_gb", {"class_weight": "balanced"}),
                F_rich, y, groups=subject_ids_for(g), n_splits=n_splits, seed=seed, labels=LABELS,
            )
        elif name == "rf_dual":
            F_dual = ECGBeatDualRichFeatures().transform(X_dual, g)
            p = out_of_fold_proba_multiclass(
                lambda: build_model("ecg_rf"),
                F_dual, y, groups=subject_ids_for(g), n_splits=n_splits, seed=seed, labels=LABELS,
            )
        else:
            raise ValueError(f"Unknown model key '{name}'.")

        raw_results[name] = analyze_oof_model(
            name, y, subject_ids_for(g), p, n_splits=n_splits, seed=seed
        )

    plot_calibration_and_pr(raw_results, y, out_fig)

    clean_models = {}
    for name, res in raw_results.items():
        clean_models[name] = {k: v for k, v in res.items() if not k.startswith("_")}

    payload = {
        "dataset_subset": "DS1",
        "ds1_groups": ds1_groups,
        "n_samples": int(len(y)),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "labels": LABELS,
        "macro_labels": MACRO_LABELS,
        "ws_grid": WS_GRID,
        "wv_grid": WV_GRID,
        "weight_f_fixed": WEIGHT_F,
        "figure": str(Path(out_fig).name),
        "models": clean_models,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run DS1-only calibration and Class S weight tuning."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["cnn_single", "cnn_dual", "hist_gb", "rf_dual"],
        default=["cnn_single", "cnn_dual", "hist_gb", "rf_dual"],
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=ROOT / "docs" / "ecg_stage_b_ds1.json")
    parser.add_argument(
        "--out-fig", type=Path, default=ROOT / "docs" / "ecg_stage_b_calibration_pr.png"
    )
    args = parser.parse_args(argv)

    payload = run_ds1_stage_b_tuning(
        models=tuple(args.models),
        n_splits=args.n_splits,
        seed=args.seed,
        out_json=args.out_json,
        out_fig=args.out_fig,
    )
    for name, info in payload["models"].items():
        raw = info["raw_oof"]
        sig = info["nested_cv"]["sigmoid"]
        print(
            f"[{name}] raw: macro={raw['macro_f1']:.4f} F1_S={raw['f1_1']:.4f} "
            f"(P={raw['precision_1']:.4f}, R={raw['recall_1']:.4f}) ECE_S={raw['ece_s']:.4f} AP_S={raw['ap_s']:.4f}"
        )
        print(
            f"  nested sigmoid argmax ECE_S={sig['argmax_metrics']['ece_s']:.4f} | "
            f"tuned: macro={sig['tuned_metrics']['macro_f1']:.4f} "
            f"F1_S={sig['tuned_metrics']['f1_1']:.4f} "
            f"(P={sig['tuned_metrics']['precision_1']:.4f}, R={sig['tuned_metrics']['recall_1']:.4f})"
        )
        print(
            f"  locked DS1 weights: raw={info['best_weights_raw']} | "
            f"sigmoid={info['best_weights_sigmoid']}"
        )
    print(f"Saved {args.out_json} and {args.out_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
