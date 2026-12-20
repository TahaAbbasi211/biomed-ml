"""Compatibility CLI for nested DS1 evaluation with the historical F=0 rule.

Prior DS2 exposure influenced this policy. No test recordings are used here.
Use eval_ecg_calibration_nested.py for the positive-F research comparison.
"""
import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed import pipeline  # noqa: E402
from biomed.data import SampleMetadata  # noqa: E402
from biomed.datasets import MITBIHDataset  # noqa: E402
from biomed.datasets.mitbih import DS1, subject_ids_for  # noqa: E402
from biomed.evaluation.calibration_cv import nested_calibration_cv, select_weights  # noqa: E402
from biomed.evaluation.mitbih import validate_identities  # noqa: E402
from biomed.models.calibrated import CalibrationMap  # noqa: E402


def analyze_oof_model(*args, **kwargs):
    """Reject the old API because a global OOF matrix cannot establish independence."""
    raise ValueError("Global OOF resplitting is unsafe. Use nested_calibration_cv with fresh fits.")


def _load(ds):
    if isinstance(ds, MITBIHDataset):
        X, y, meta = ds.load_with_metadata()
        records = meta.record_ids
        validate_identities(ds, meta, X, y, records)
    else:
        # Legacy injected synthetic datasets only. These IDs never describe WFDB annotations.
        X, y, records = ds.load()
        meta = None
    if records is None or not set(records).issubset(DS1):
        raise ValueError(f"DS1 only. DS2 or unknown records: {set([] if records is None else records) - set(DS1)}")
    if meta is None:
        pos = np.arange(len(y))
        meta = SampleMetadata(subject_ids_for(records), records,
                              np.char.add("fixture_", pos.astype(str)), pos)
    return X, y, meta


def plot_calibration_and_pr(model_results, y, out_path):
    """Plot Class S DS1 outer OOF reliability diagram and Precision-Recall curves."""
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
            label=f"{label} sigmoid (ECE_S={res['sigmoid_oof']['ece_s']:.3f})",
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
    ax_pr.set_title("Class S Precision-Recall (DS1 outer OOF)")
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
                           n_splits=5, seed=42, dataset=None, dual_dataset=None,
                           out_json=None, out_fig=None):
    """Evaluate the historical decision policy on newly generated nested predictions."""
    dest = ROOT / "outputs" / "part1b" / f"stage_b_{uuid4().hex}"
    path = Path(out_json) if out_json else dest / "stage_b.json"
    figure = Path(out_fig) if out_fig else dest / "stage_b.png"
    if path.exists() or figure.exists() or path.resolve() == figure.resolve():
        raise FileExistsError("Choose fresh Stage B destinations")
    single = _load(dataset if dataset is not None else MITBIHDataset(
        subset="DS1", use_cache=False, as_batch=True))
    _, y, meta = single
    dual = None
    if set(models) & {"cnn_dual", "rf_dual"}:
        dual = _load(dual_dataset if dual_dataset is not None else MITBIHDataset(
            subset="DS1", use_cache=False, extra_leads=["secondary"], as_batch=True))
        if not (np.array_equal(y, dual[1]) and np.array_equal(meta.sample_ids, dual[2].sample_ids)
                and np.array_equal(meta.record_ids, dual[2].record_ids)):
            raise ValueError("DS1 leads do not align")
    configs = {"hist_gb": "research_ecg_hist_gb_ds1_cv", "rf_dual": "ecg_rf_dual_rich",
               "cnn_single": "ecg_cnn", "cnn_dual": "ecg_cnn_dual"}
    results, curves = {}, {}
    for name in models:
        cfg = pipeline.load_config(ROOT / "configs" / (configs[name] + ".yaml"))
        cfg["model"].pop("decision_weights", None)
        cfg["model"].pop("calibration", None)
        params = cfg["model"].setdefault("params", {})
        params["seed" if name.startswith("cnn") else "random_state"] = seed
        if name == "rf_dual":
            params["n_jobs"] = 1
        X = (dual if name.endswith("_dual") else single)[0]
        parts, arrays = nested_calibration_cv(
            pipeline.make_model_factory(cfg), X, y, meta,
            feature_factory=pipeline.make_feature_factory(cfg),
            outer_splits=n_splits, inner_splits=min(3, n_splits), seed=seed, f_weights=(0.,))
        # Development-only final weights. No evaluation uses these global fitted weights.
        p = arrays["proba_raw"]
        calibrated = CalibrationMap("sigmoid").fit(p, y).transform(p)
        parts["best_weights_sigmoid"] = select_weights(y, calibrated, 0.)
        parts["best_weights_raw"] = select_weights(y, p, 0.)
        parts["base_config"] = cfg["model"]
        results[name] = parts
        curves[name] = {"_p_raw": p, "_p_sigmoid": arrays["proba_sigmoid"],
                        "raw_oof": parts["methods"]["raw"]["pooled"],
                        "sigmoid_oof": parts["methods"]["sigmoid"]["pooled"]}
    plot_calibration_and_pr(curves, y, figure)
    payload = dict(dataset_subset="DS1", ds1_groups=np.unique(meta.record_ids).tolist(),
                   n_samples=len(y), n_splits=n_splits, seed=seed, weight_f_fixed=0.,
                   protocol="Nested grouped DS1 with historical DS2-informed F=0 policy",
                   weight_note="Global best_weights are training outputs only",
                   figure=figure.name, models=results)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print("Saved", path, figure)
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
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--out-fig", type=Path, default=None
    )
    args = parser.parse_args(argv)

    run_ds1_stage_b_tuning(
        models=tuple(args.models),
        n_splits=args.n_splits,
        seed=args.seed,
        out_json=args.out_json,
        out_fig=args.out_fig,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
