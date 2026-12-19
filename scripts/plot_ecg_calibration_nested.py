"""Audit local DS1 predictions and export aggregate results and research figures."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from biomed.datasets.mitbih import DS1, subject_ids_for  # noqa: E402
from biomed.evaluation.calibration_cv import probability_metrics, split_info  # noqa: E402
from biomed.evaluation.prediction_archive import archive_hashes, verified_predictions  # noqa: E402
from biomed.evaluation.probabilities import validate_proba  # noqa: E402
from biomed.models.weighted import weighted_decision_indices  # noqa: E402

NAMES = {"hist_gb": "HistGB", "logreg": "Logistic regression", "rf": "Random forest"}
STYLES = {"raw": ("Raw", "#204985", "o"), "temperature": ("Temperature", "#c64f14", "s"),
          "sigmoid": ("Sigmoid", "#007662", "^")}
METRICS = dict(log_loss="Log loss", brier="Brier score", ece="Top-label ECE", ece_s="S ECE")


def verify_split(trace, groups, train, valid):
    expected = split_info(groups, train, valid)
    if expected["subject_overlap_count"] or any(trace[k] != v for k, v in expected.items()):
        raise ValueError("Saved split audit disagrees with row membership")


def compare(actual, expected):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Missing metric keys")
        for key in actual:
            compare(actual[key], expected[key])
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError("Inconsistent metric lengths")
        for a, b in zip(actual, expected):
            compare(a, b)
    elif isinstance(actual, (float, int)):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    elif actual != expected:
        raise ValueError("Mismatched metric")


def audit_snapshots(path, report, manifest_sha256=None):
    """Audit the bytes once and retain the same read-only rows for downstream work."""
    if report["subset"] != "DS1" or report["class_order"] != list("NSVF"):
        raise ValueError("Expected complete DS1 research results")
    hashes = archive_hashes(path, report, manifest_sha256)
    if not report["models"] or not set(report["models"]).issubset(NAMES):
        raise ValueError("Unknown or empty DS1 model set")
    paired = None
    curves = {}
    snapshots = {}
    for key, result in report["models"].items():
        with verified_predictions(path / f"{key}.npz", hashes) as data:
            y, ids, outer = data["targets"], data["sample_ids"], data["outer_fold"]
            g, records = data["subject_ids"], data["record_ids"]
            if (set(records) != set(DS1) or len(np.unique(ids)) != 50969 or len(ids) != len(y)
                    or hashlib.sha256(ids.tobytes()).hexdigest() != report["sample_digest"]):
                raise ValueError("Unexpected DS1 identities")
            np.testing.assert_array_equal(g, subject_ids_for(records))
            np.testing.assert_array_equal(np.bincount(y), [45824, 943, 3788, 414])
            np.testing.assert_array_equal(np.unique(outer), np.arange(report["outer_splits"]))
            if paired is not None:
                for a, b in zip(paired, (y, ids, g, outer)):
                    np.testing.assert_array_equal(a, b)
            paired = (y, ids, g, outer)
            if len(result["folds"]) != report["outer_splits"]:
                raise ValueError("Incomplete outer evaluation")
            for i, fold in enumerate(result["folds"]):
                if len(fold["inner"]) != report["inner_splits"]:
                    raise ValueError("Incomplete inner evaluation")
                tr = data[f"inner_rows_{i}"]
                va = np.flatnonzero(outer == i)
                np.testing.assert_array_equal(np.sort(tr), np.flatnonzero(outer != i))
                verify_split(fold, g, tr, va)
                membership = data[f"inner_fold_{i}"]
                validate_proba(data[f"inner_proba_{i}"], len(tr), 4)
                np.testing.assert_array_equal(np.unique(membership), np.arange(report["inner_splits"]))
                for j, inner in enumerate(fold["inner"]):
                    verify_split(inner, g, tr[membership != j], tr[membership == j])
            curves[key] = {}
            rows = dict(targets=y, subject_ids=g, sample_ids=ids, record_ids=records, outer_fold=outer)
            snapshots[key] = rows
            for name, info in result["methods"].items():
                source = "sigmoid" if name.startswith("sigmoid_f") else name
                if source not in STYLES or info["probability_source"] != source:
                    raise ValueError(f"Unexpected probability source for {key}/{name}")
                p = validate_proba(data["proba_" + source], len(y), 4)
                pred = data["pred_" + name]
                if name == "raw":
                    rows["proba_raw"] = p
                rows["pred_" + name] = pred
                compare(probability_metrics(y, p, pred), info["pooled"])
                for i, fold in enumerate(result["folds"]):
                    mask = outer == i
                    w = fold["weights"].get(name, [1]*4)
                    np.testing.assert_array_equal(weighted_decision_indices(p[mask], w), pred[mask])
                    compare(probability_metrics(y[mask], p[mask], pred[mask]), fold["metrics"][name])
                for field in METRICS:
                    compare(float(np.mean([f["metrics"][name][field] for f in result["folds"]])),
                            info["mean_fold"][field])
                if name in STYLES:
                    curves[key][name] = precision_recall_curve(y == 1, p[:, 1])[:2]
            for value in rows.values():
                value.setflags(write=False)
    return curves, snapshots, hashes


def audit(path, report, manifest_sha256=None):
    """Return curves after the same validation used for DS1 and holdout scoring."""
    return audit_snapshots(path, report, manifest_sha256)[0]


def aggregates(obj):
    """Omit local subject lists, run identifiers and per-beat material."""
    if isinstance(obj, dict):
        return {k: aggregates(v) for k, v in obj.items()
                if k not in ("train_subjects", "validation_subjects", "run", "sample_digest")}
    if isinstance(obj, list):
        return [aggregates(o) for o in obj]
    return obj


def figures(models, curves, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#94a3b8", "axes.titleweight": "bold",
                         "axes.labelcolor": "#24364d", "figure.facecolor": "white",
                         "axes.grid": True, "grid.alpha": .18, "axes.axisbelow": True})
    n = len(models)
    legend = [Line2D([], [], color=c, marker=m, label=title) for title, c, m in STYLES.values()]

    def save(fig, suffix, title, foot, handles=None):
        fig.suptitle(title, x=.06, ha="left", y=.98, fontsize=15, weight="bold", color="#152d48")
        if handles:
            fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False,
                       bbox_to_anchor=(.98, .93))
        fig.text(.06, .025, foot, fontsize=9, color="#40546a")
        fig.tight_layout(rect=(.015, .07, .99, .88 if handles else .94))
        fig.savefig(out / f"ecg_nested_{suffix}.png", dpi=210)
        plt.close(fig)

    fig, axes = plt.subplots(2, n, figsize=(max(10, n*4.2), 7.8), squeeze=False)
    for col, (key, result) in enumerate(models.items()):
        for row, field in enumerate(("reliability", "reliability_s")):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], "--", c="#8093a7", lw=1.2)
            for name, (_, color, marker) in STYLES.items():
                bins = result["methods"][name]["pooled"][field]
                x, y = zip(*[(b["predicted"], b["observed"]) for b in bins])
                ax.plot(x, y, color=color, lw=1.35)
                ax.scatter(x, y, color=color, marker=marker, edgecolor="white", lw=.45,
                           s=[13 + 13*np.log10(b["count"]) for b in bins], zorder=3)
            ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025))
            if row == 0:
                ax.set_title(NAMES[key])
            ax.set_xlabel("Mean top probability" if not row else "Mean probability of S")
            if col == 0:
                ax.set_ylabel("Observed accuracy" if not row else "Observed S fraction")
    save(fig, "reliability", "DS1   /   Reliability across held-out subjects",
         "Pooled outer predictions   •   10 uniform bins   •   Larger markers indicate more beats (log scale)   •   Dashed line indicates ideal calibration.", legend)

    fig, axes = plt.subplots(1, n, figsize=(max(10, n*4.2), 4.8), squeeze=False)
    for ax, (key, result) in zip(axes[0], models.items()):
        for name, (label, color, _) in STYLES.items():
            precision, recall = curves[key][name]
            ap = result["methods"][name]["pooled"]["ap_s"]
            ax.step(recall, precision, where="post", label=f"{label}   AP {ap:.3f}",
                    color=color, lw=1.25)
        ax.axhline(943/50969, color="#506581", ls="--", lw=1)
        ax.set(title=NAMES[key], xlabel="Recall", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(frameon=False, loc="upper right", fontsize=8)
    axes[0, 0].set_ylabel("Precision")
    save(fig, "class_s_pr", "DS1   /   Supraventricular beats (S)",
         "Pooled outer predictions   •   AP is average precision   •   Dashed line marks prevalence (943 of 50,969 beats).")

    fig, axes = plt.subplots(n, 4, figsize=(12.8, max(5, 2.45*n)), squeeze=False)
    for row, (key, result) in enumerate(models.items()):
        for col, (field, title) in enumerate(METRICS.items()):
            ax = axes[row, col]
            for fold in result["folds"]:
                values = [fold["metrics"][m][field] for m in STYLES]
                ax.plot(values, range(3), "o-", color="#8ba1b6", alpha=.62, ms=4, lw=1)
            for i, (name, (_, color, marker)) in enumerate(STYLES.items()):
                x = result["methods"][name]["pooled"][field]
                ax.scatter(x, i, marker=marker, color=color, s=68, edgecolor="white", zorder=4)
            ax.set(yticks=range(3), yticklabels=[a[0] for a in STYLES.values()] if not col else [],
                   ylim=(2.45, -.45), xlim=(0, None))
            ax.locator_params(axis="x", nbins=4)
            if row == 0:
                ax.set_title(title)
            if not col:
                ax.set_ylabel(NAMES[key], weight="bold")
    save(fig, "calibration_comparison", "DS1   /   Calibration error by validation fold",
         "Grey lines pair the same validation subjects across rules   •   Coloured markers show pooled errors   •   Lower is better.", legend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest-sha256", help="Trusted pin printed by the nested run")
    parser.add_argument("--iterations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "ecg_calibration_nested_summary.json"
    if path.exists() or any(args.out.glob("ecg_nested_*.png")):
        raise FileExistsError("Choose a fresh output directory")
    report = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    study = json.loads((args.iterations / "summary.json").read_text(encoding="utf-8"))
    if (study["subset"] != "DS1" or study["n_samples"] != 50969 or study["early_stopping"]
            or study["selected_max_iter"] != study["refit_iterations"]
            or any(f["subject_overlap_count"] for f in study["folds"])):
        raise ValueError("Invalid grouped iteration audit")
    means = np.mean([f["scores"] for f in study["folds"]], axis=0)
    np.testing.assert_allclose(means, study["mean_scores"])
    if study["selected_max_iter"] != study["candidates"][int(np.argmax(means))]:
        raise ValueError("Selected count disagrees with the prespecified objective")
    curves = audit(args.run, report, args.manifest_sha256)
    figures(report["models"], curves, args.out)
    # Keep pooled calibration bins once per probability source. Full fold
    # tables, including all nonempty bins, remain in the local report.
    for model in report["models"].values():
        fold_metrics = [m for f in model["folds"] for m in f["metrics"].values()]
        repeated = [v["pooled"] for k, v in model["methods"].items()
                    if k != v["probability_source"]]
        for metrics in fold_metrics + repeated:
            del metrics["reliability"], metrics["reliability_s"], metrics["class_order"]
    report["separate_iteration_study"] = study
    report["class_counts"] = [45824, 943, 3788, 414]
    report["verification"] = "Recomputed all fold and pooled metrics, group membership and weighted decisions"
    with path.open("x", encoding="utf-8") as f:
        json.dump(aggregates(report), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
