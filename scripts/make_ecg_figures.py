"""Generate ECG benchmark figures used in the README from real MIT-BIH runs."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import MITBIHDataset  # noqa: E402
from biomed.datasets.mitbih import DS1, DS2, FS, PRE, subject_ids_for  # noqa: E402
from biomed.evaluation._split import fit_model  # noqa: E402
from biomed.pipeline import (load_config, make_feature_factory,  # noqa: E402
                             make_model_factory, run_experiment)

CLASS_DISPLAY = [
    (0, "N (Normal)"),
    (1, "S (Supraventricular)"),
    (2, "V (Ventricular)"),
    (3, "F (Fusion)"),
]


def plot_example_beats(X, y, out_path, fs=FS, pre=PRE, beat_len=200):
    """Plot one representative MIT-BIH beat waveform per AAMI class."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    width = min(beat_len, X_arr.shape[1])
    t_ms = (np.arange(width) - pre) / float(fs) * 1000.0

    fig, axes = plt.subplots(len(CLASS_DISPLAY), 1, figsize=(9, 7), sharex=True)
    for ax, (cls_id, label) in zip(axes, CLASS_DISPLAY):
        matches = X_arr[y_arr == cls_id]
        if len(matches) == 0:
            raise ValueError(f"No samples found for class {cls_id} ({label}).")
        ax.plot(t_ms, matches[0, :width], linewidth=1.0)
        ax.axvline(0.0, color="crimson", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel(f"Time relative to R peak (ms, {width} samples at {fs} Hz)")
    fig.suptitle("Example MIT-BIH ECG beat from each AAMI class")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_ecg_confusion_matrices(y_true, preds_by_name, out_path,
                                labels=(0, 1, 2, 3),
                                class_names=("N", "S", "V", "F")):
    """Plot side-by-side DS2 confusion matrices for ECG models."""
    items = list(preds_by_name.items())
    if not items:
        raise ValueError("preds_by_name must contain at least one model.")

    fig, axes = plt.subplots(1, len(items), figsize=(5.25 * len(items), 4.5))
    axes_list = np.atleast_1d(axes).ravel()
    for ax, (title, pred) in zip(axes_list, items):
        ConfusionMatrixDisplay.from_predictions(
            y_true, pred, labels=list(labels),
            display_labels=list(class_names), ax=ax, colorbar=False,
        )
        ax.set_title(title)

    fig.suptitle("MIT-BIH conventional DS2 (21 unseen subjects, 1 shared)")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def _plot_metric_panel(ax, rows, title, with_std=False):
    metrics = [
        ("macro_f1", "Macro-F1 (N,S,V)"),
        ("f1_0", "F1 N"),
        ("f1_1", "F1 S"),
        ("f1_2", "F1 V"),
    ]
    x = np.arange(len(metrics))
    n_models = len(rows)
    bar_w = 0.80 / max(n_models, 1)
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * bar_w

    for i, row in enumerate(rows):
        vals = [float(row[key]) for key, _ in metrics]
        errs = None
        if with_std:
            errs = [float(row.get(f"{key}_std", 0.0)) for key, _ in metrics]
        ax.bar(
            x + offsets[i], vals, width=bar_w,
            yerr=errs, capsize=2.5 if with_std else 0,
            label=row["label"], alpha=0.9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right", ncol=2 if n_models > 4 else 1)


def plot_ecg_model_comparison(ds1_cv_rows, ds2_rows, out_path):
    """Plot DS1 5-fold CV and DS1->DS2 holdout F1 comparisons across models."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)
    _plot_metric_panel(
        axes[0], ds1_cv_rows,
        "DS1 5-fold patient-grouped CV (mean ± std)", with_std=True,
    )
    _plot_metric_panel(
        axes[1], ds2_rows,
        "Conventional DS2 (21 unseen, 1 shared)", with_std=False,
    )

    fig.suptitle("MIT-BIH ECG model benchmark (AAMI N, S, V)")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def _load_or_run_summary(cfg_path):
    cfg = load_config(cfg_path)
    summary_path = ROOT / cfg.get("output_dir", "outputs") / cfg["experiment"] / "summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        return payload["summary"]
    _, summary = run_experiment(cfg, save=True)
    return summary


def _fit_and_predict_ds2(cfg_path, dataset, X_tr, y_tr, g_tr, X_te, g_te):
    cfg = load_config(cfg_path)
    fe = make_feature_factory(cfg, dataset)()
    F_tr = fe.fit_transform(X_tr, y_tr, g_tr)
    F_te = fe.transform(X_te, g_te)
    model = make_model_factory(cfg)()
    fit_model(model, F_tr, y_tr, subject_ids_for(g_tr))
    return model.predict(F_te)


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    dataset = MITBIHDataset()
    X, y, groups = dataset.load()
    g_str = np.asarray(groups).astype(str)
    train_mask = np.isin(g_str, DS1)
    test_mask = np.isin(g_str, DS2)

    plot_example_beats(X[train_mask], y[train_mask], docs / "ecg_beats.png")

    ds1_specs = [
        ("RF (57 base)", ROOT / "configs" / "ecg_rf_ds1_cv.yaml"),
        ("LogReg (90 rich)", ROOT / "configs" / "ecg_logreg_rich_ds1_cv.yaml"),
        ("RF (90 rich)", ROOT / "configs" / "ecg_rf_rich_ds1_cv.yaml"),
        ("HistGB (90 rich)", ROOT / "configs" / "ecg_hist_gb_rich_ds1_cv.yaml"),
    ]
    ds1_rows = [{"label": name, **_load_or_run_summary(path)} for name, path in ds1_specs]

    ds2_specs = [
        ("RF (57 plain)", ROOT / "configs" / "ecg_rf_plain.yaml"),
        ("RF (57 weighted)", ROOT / "configs" / "ecg_rf.yaml"),
        ("LogReg (90 rich)", ROOT / "configs" / "ecg_logreg_rich.yaml"),
        ("RF (90 rich)", ROOT / "configs" / "ecg_rf_rich.yaml"),
        ("HistGB (90 rich)", ROOT / "configs" / "ecg_hist_gb_rich.yaml"),
        ("Hybrid 1D CNN", ROOT / "configs" / "ecg_cnn.yaml"),
    ]
    ds2_rows = [{"label": name, **_load_or_run_summary(path)} for name, path in ds2_specs]
    plot_ecg_model_comparison(ds1_rows, ds2_rows, docs / "ecg_model_comparison.png")

    X_tr, y_tr, g_tr = X[train_mask], y[train_mask], groups[train_mask]
    X_te, y_te, g_te = X[test_mask], y[test_mask], groups[test_mask]

    hgb_pred = _fit_and_predict_ds2(
        ROOT / "configs" / "ecg_hist_gb_rich.yaml",
        dataset, X_tr, y_tr, g_tr, X_te, g_te,
    )
    cnn_pred = _fit_and_predict_ds2(
        ROOT / "configs" / "ecg_cnn.yaml",
        dataset, X_tr, y_tr, g_tr, X_te, g_te,
    )

    plot_ecg_confusion_matrices(
        y_te,
        {
            "HistGradientBoosting (90 rich)": hgb_pred,
            "Hybrid 1D CNN (2ch + 15 RR)": cnn_pred,
        },
        docs / "ecg_confusion_matrix.png",
    )

    saved = sorted(p.name for p in docs.glob("ecg_*.png"))
    print("saved:", *saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
