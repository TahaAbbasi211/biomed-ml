"""Evaluate hyperparameter tuning (nested CV) and cluster bootstrap CIs across tasks."""
import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import BonnEEGDataset, HeartDiseaseDataset, MITBIHDataset  # noqa: E402
from biomed.datasets.mitbih import DS1, DS2, subject_ids_for  # noqa: E402
from biomed.evaluation.mitbih import CONVENTIONAL, partition_overlap  # noqa: E402
from biomed.evaluation import (  # noqa: E402
    bootstrap_metric_ci,
    compute_metrics,
    nested_cross_validate,
    paired_bootstrap_diff,
)
from biomed.evaluation._split import fit_model  # noqa: E402
from biomed.features import (  # noqa: E402
    BandPowerFeatures,
    CombinedFeatures,
    ECGBeatRichFeatures,
    EEGComplexityFeatures,
    StatsFeatures,
)
from biomed.inference import load_bundle  # noqa: E402
from biomed.models import build_model  # noqa: E402
from biomed.pipeline import (  # noqa: E402
    load_config,
    make_feature_factory,
    make_model_factory,
)
from biomed.preprocessing import PREPROCESSORS  # noqa: E402


def _cv_oof_predictions(model_factory, X, y, groups=None, n_splits=5, seed=42):
    """Run grouped or stratified CV and return (fold_summary, oof_pred, oof_proba_1d)."""
    X_arr = np.asarray(X)
    y_arr = np.asarray(y, dtype=int)
    groups_arr = None if groups is None else np.asarray(groups)
    use_grouped = groups_arr is not None

    if use_grouped:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(X_arr, y_arr, groups_arr)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(X_arr, y_arr)

    oof_pred = np.zeros(len(y_arr), dtype=int)
    oof_proba = np.zeros(len(y_arr), dtype=float)
    rows = []
    for tr, te in splits:
        if use_grouped:
            assert set(groups_arr[tr]).isdisjoint(groups_arr[te]), "group leakage!"
        model = model_factory()
        fit_model(model, X_arr[tr], y_arr[tr], None if groups_arr is None else groups_arr[tr])
        pred = np.asarray(model.predict(X_arr[te]), dtype=int)
        proba = np.asarray(model.predict_proba(X_arr[te])[:, 1], dtype=float)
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


def _summarize_nested_df(folds):
    skip = {"repeat", "fold", "n_train", "n_test", "outer_n_train", "outer_n_test", "selected_params"}
    metric_cols = [c for c in folds.columns if c not in skip]
    out = {}
    for c in metric_cols:
        out[c] = round(float(folds[c].mean()), 4)
        if len(folds) > 1:
            out[f"{c}_std"] = round(float(folds[c].std(ddof=1)), 4)
    return out


def evaluate_heart_stage_d(X, y, outer_splits=5, inner_splits=3, n_boot=2000, seed=42):
    """Compare default 5-fold CV vs. 5x3 nested CV + bootstrap CIs on Heart Cleveland."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = (np.asarray(y) == 1).astype(int)

    def build_heart_pipe(model_name, params):
        return make_pipeline(
            PREPROCESSORS["heart_tabular"](),
            build_model(model_name, params),
        )

    lr_def_sum, lr_def_pred, lr_def_proba = _cv_oof_predictions(
        lambda: build_heart_pipe("logreg", {}),
        X_arr, y_arr, groups=None, n_splits=outer_splits, seed=seed,
    )
    rf_def_sum, rf_def_pred, rf_def_proba = _cv_oof_predictions(
        lambda: build_heart_pipe("random_forest", {}),
        X_arr, y_arr, groups=None, n_splits=outer_splits, seed=seed,
    )

    lr_grid = {"C": [0.05, 0.2, 0.5, 1.0, 2.0, 5.0]}
    lr_folds, lr_oof = nested_cross_validate(
        lambda cand: build_heart_pipe("logreg", cand),
        X_arr, y_arr, param_grid=lr_grid, groups=None,
        outer_splits=outer_splits, inner_splits=inner_splits,
        seed=seed, grouped=False, task="binary", scoring="roc_auc", return_oof=True,
    )

    rf_grid = {"max_depth": [3, 6, None], "min_samples_leaf": [1, 4]}
    rf_folds, rf_oof = nested_cross_validate(
        lambda cand: build_heart_pipe("random_forest", {"n_estimators": 150, **cand}),
        X_arr, y_arr, param_grid=rf_grid, groups=None,
        outer_splits=outer_splits, inner_splits=inner_splits,
        seed=seed, grouped=False, task="binary", scoring="roc_auc", return_oof=True,
    )

    boot_metrics = ["roc_auc", "f1", "accuracy"]
    models = {
        "logreg_default": {
            "cv_summary": lr_def_sum,
            "bootstrap_ci": bootstrap_metric_ci(
                y_arr, lr_def_pred, proba=lr_def_proba, groups=None,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
        },
        "logreg_nested": {
            "param_grid": lr_grid,
            "cv_summary": _summarize_nested_df(lr_folds),
            "selected_params": lr_oof["selected_params"],
            "bootstrap_ci": bootstrap_metric_ci(
                y_arr, lr_oof["pred"], proba=lr_oof["proba"], groups=None,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
        },
        "rf_default": {
            "cv_summary": rf_def_sum,
            "bootstrap_ci": bootstrap_metric_ci(
                y_arr, rf_def_pred, proba=rf_def_proba, groups=None,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
        },
        "rf_nested": {
            "param_grid": rf_grid,
            "base_params": {"n_estimators": 150},
            "cv_summary": _summarize_nested_df(rf_folds),
            "selected_params": rf_oof["selected_params"],
            "bootstrap_ci": bootstrap_metric_ci(
                y_arr, rf_oof["pred"], proba=rf_oof["proba"], groups=None,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
        },
    }

    paired = {}
    pair_specs = [
        ("logreg_nested_vs_default", lr_def_pred, lr_oof["pred"], lr_def_proba, lr_oof["proba"]),
        ("rf_nested_vs_default", rf_def_pred, rf_oof["pred"], rf_def_proba, rf_oof["proba"]),
        ("rf_default_vs_logreg_default", lr_def_pred, rf_def_pred, lr_def_proba, rf_def_proba),
    ]
    for pkey, pa, pb, pba, pbb in pair_specs:
        paired[pkey] = {
            m: paired_bootstrap_diff(
                y_arr, pa, pb, proba_a=pba, proba_b=pbb, groups=None,
                metric=m, task="binary", n_boot=n_boot, seed=seed,
            )
            for m in ("roc_auc", "f1")
        }

    return {
        "status": "ok",
        "dataset": "heart_cleveland",
        "n_samples": int(len(y_arr)),
        "n_patients": int(len(y_arr)),
        "n_boot": int(n_boot),
        "outer_splits": int(outer_splits),
        "inner_splits": int(inner_splits),
        "models": models,
        "paired_diffs": paired,
    }


def evaluate_eeg_stage_d(X, y, groups, outer_splits=5, inner_splits=3, n_boot=2000, seed=42):
    """Evaluate Bonn EEG S vs {F, N} with nested CV and recording-clustered bootstrap CIs."""
    X_arr = np.asarray(X)
    y_bin = (np.asarray(y) == 1).astype(int)
    g_arr = np.asarray(groups)

    fe_21 = CombinedFeatures([
        StatsFeatures(),
        BandPowerFeatures(fs=173.61, nperseg=128),
    ])
    fe_28 = CombinedFeatures([
        StatsFeatures(),
        BandPowerFeatures(fs=173.61, nperseg=128),
        EEGComplexityFeatures(fs=173.61, nperseg=128),
    ])
    F_21 = fe_21.transform(X_arr, g_arr)
    F_28 = fe_28.transform(X_arr, g_arr)

    lr_sum, lr_pred, lr_proba = _cv_oof_predictions(
        lambda: build_model("logreg"), F_21, y_bin, groups=g_arr, n_splits=outer_splits, seed=seed
    )
    rf21_sum, rf21_pred, rf21_proba = _cv_oof_predictions(
        lambda: build_model("random_forest"), F_21, y_bin, groups=g_arr, n_splits=outer_splits, seed=seed
    )
    rf28_sum, rf28_pred, rf28_proba = _cv_oof_predictions(
        lambda: build_model("random_forest"), F_28, y_bin, groups=g_arr, n_splits=outer_splits, seed=seed
    )

    rf_grid = {"max_depth": [10, 20, None], "min_samples_leaf": [1, 3]}
    nested_folds, nested_oof = nested_cross_validate(
        lambda cand: build_model("random_forest", {"n_estimators": 150, **cand}),
        F_28, y_bin, param_grid=rf_grid, groups=g_arr,
        outer_splits=outer_splits, inner_splits=inner_splits,
        seed=seed, grouped=True, task="binary", scoring="f1", return_oof=True,
    )

    boot_metrics = ["accuracy", "f1", "roc_auc"]
    models = {
        "logreg_21": {
            "n_features": 21,
            "cv_summary": lr_sum,
            "bootstrap_ci": bootstrap_metric_ci(
                y_bin, lr_pred, proba=lr_proba, groups=g_arr,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
        },
        "rf_21": {
            "n_features": 21,
            "cv_summary": rf21_sum,
            "bootstrap_ci": bootstrap_metric_ci(
                y_bin, rf21_pred, proba=rf21_proba, groups=g_arr,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
        },
        "rf_28": {
            "n_features": 28,
            "cv_summary": rf28_sum,
            "bootstrap_ci": bootstrap_metric_ci(
                y_bin, rf28_pred, proba=rf28_proba, groups=g_arr,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
        },
        "rf_28_nested": {
            "n_features": 28,
            "param_grid": rf_grid,
            "base_params": {"n_estimators": 150},
            "cv_summary": _summarize_nested_df(nested_folds),
            "selected_params": nested_oof["selected_params"],
            "bootstrap_ci": bootstrap_metric_ci(
                y_bin, nested_oof["pred"], proba=nested_oof["proba"], groups=g_arr,
                metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
            ),
        },
    }

    naive_rf28 = bootstrap_metric_ci(
        y_bin, rf28_pred, proba=rf28_proba, groups=None,
        metrics=boot_metrics, task="binary", n_boot=n_boot, seed=seed,
    )
    clust_rf28 = models["rf_28"]["bootstrap_ci"]["metrics"]["f1"]
    naive_f1 = naive_rf28["metrics"]["f1"]
    clust_w = float(clust_rf28["ci_high"] - clust_rf28["ci_low"])
    naive_w = float(naive_f1["ci_high"] - naive_f1["ci_low"])

    paired = {
        "rf_28_vs_rf_21": {
            m: paired_bootstrap_diff(
                y_bin, rf21_pred, rf28_pred, proba_a=rf21_proba, proba_b=rf28_proba,
                groups=g_arr, metric=m, task="binary", n_boot=n_boot, seed=seed,
            )
            for m in ("f1", "roc_auc")
        },
        "rf_28_nested_vs_rf_28": {
            m: paired_bootstrap_diff(
                y_bin, rf28_pred, nested_oof["pred"], proba_a=rf28_proba, proba_b=nested_oof["proba"],
                groups=g_arr, metric=m, task="binary", n_boot=n_boot, seed=seed,
            )
            for m in ("f1", "roc_auc")
        },
    }

    return {
        "status": "ok",
        "dataset": "eeg_bonn (sets S, F, N)",
        "n_samples": int(len(y_bin)),
        "n_recordings": int(len(np.unique(g_arr))),
        "n_boot": int(n_boot),
        "outer_splits": int(outer_splits),
        "inner_splits": int(inner_splits),
        "models": models,
        "naive_vs_clustered_rf28": {
            "clustered": clust_rf28,
            "naive": naive_f1,
            "cluster_ci_width": round(clust_w, 6),
            "naive_ci_width": round(naive_w, 6),
            "width_ratio": round(clust_w / naive_w, 2) if naive_w > 0 else None,
        },
        "paired_diffs": paired,
    }


def _fit_predict_ds1_to_ds2(cfg_path, X_ds1, y_ds1, g_ds1, X_ds2, g_ds2):
    cfg = load_config(cfg_path)
    fe = make_feature_factory(cfg)()
    if fe.is_stateful:
        F_tr = fe.fit_transform(X_ds1, y_ds1, g_ds1)
        F_te = fe.transform(X_ds2, g_ds2)
    else:
        F_tr = fe.transform(X_ds1, g_ds1)
        F_te = fe.transform(X_ds2, g_ds2)
    model = make_model_factory(cfg)()
    fit_model(model, F_tr, y_ds1, subject_ids_for(g_ds1))
    pred = np.asarray(model.predict(F_te), dtype=int)
    del F_tr, F_te, model, fe
    gc.collect()
    return pred


def evaluate_ecg_stage_d(n_boot=2000, seed=42, include_cnn=True, outer_splits=5, inner_splits=3):
    """Conventional DS2 shares one DS1 subject. Cluster by subject within DS2."""
    try:
        X_ds1, y_ds1, g_ds1 = MITBIHDataset(subset="DS1").load()
        X_ds2, y_ds2, g_ds2 = MITBIHDataset(subset="DS2").load()
    except FileNotFoundError as exc:
        return {"status": "skipped", "reason": f"MIT-BIH raw data unavailable: {exc}"}

    if set(g_ds1) != set(DS1) or set(g_ds2) != set(DS2):
        raise RuntimeError("Incomplete or unexpected conventional MIT-BIH records.")
    subjects_ds1, subjects_ds2 = subject_ids_for(g_ds1), subject_ids_for(g_ds2)

    labels = [0, 1, 2, 3]
    macro_labels = [0, 1, 2]
    ecg_metrics = ["accuracy", "macro_f1", "f1_0", "f1_1", "f1_2"]

    # Part 1: DS1 5x3 patient-grouped nested CV (ecg_rf, 90 rich)
    F_ds1_90 = ECGBeatRichFeatures().transform(X_ds1, g_ds1)
    ds1_grid = {"max_depth": [10, 20, None], "min_samples_leaf": [3, 10]}
    ds1_folds, ds1_oof = nested_cross_validate(
        lambda cand: build_model("ecg_rf", cand),
        F_ds1_90, y_ds1, param_grid=ds1_grid, groups=subjects_ds1,
        outer_splits=outer_splits, inner_splits=inner_splits,
        seed=seed, grouped=True, task="multiclass",
        labels=labels, macro_labels=macro_labels, scoring="macro_f1", return_oof=True,
    )
    ds1_nested = {
        "dataset": "DS1",
        "n_samples": int(len(y_ds1)),
        "n_patients": int(len(np.unique(subjects_ds1))),
        "model": "ecg_rf (90 rich)",
        "param_grid": ds1_grid,
        "cv_summary": _summarize_nested_df(ds1_folds),
        "selected_params": ds1_oof["selected_params"],
        "bootstrap_ci": bootstrap_metric_ci(
            y_ds1, ds1_oof["pred"], groups=subjects_ds1, metrics=ecg_metrics,
            task="multiclass", labels=labels, macro_labels=macro_labels,
            n_boot=n_boot, seed=seed,
        ),
    }
    del F_ds1_90
    gc.collect()

    # Part 2: DS1 -> conventional DS2 (one shared subject), patient-clustered 95% CIs
    ds2_preds = {}
    ds2_models = {}

    for mkey, rel_cfg in [
        ("ecg_rf_57_weighted", "configs/ecg_rf.yaml"),
        ("ecg_rf_90_rich", "configs/ecg_rf_rich.yaml"),
    ]:
        pred = _fit_predict_ds1_to_ds2(ROOT / rel_cfg, X_ds1, y_ds1, g_ds1, X_ds2, g_ds2)
        ds2_preds[mkey] = pred
        ds2_models[mkey] = {
            "config": rel_cfg,
            "bootstrap_ci": bootstrap_metric_ci(
                y_ds2, pred, groups=subjects_ds2, metrics=ecg_metrics,
                task="multiclass", labels=labels, macro_labels=macro_labels,
                n_boot=n_boot, seed=seed,
            ),
        }

    bundle_path = ROOT / "models" / "ecg_hist_gb_rich_ds1_cv.joblib"
    if bundle_path.exists():
        bundle = load_bundle(bundle_path)
        F_ds2_hgb = bundle["features"].transform(X_ds2, g_ds2)
        pred_hgb = np.asarray(bundle["model"].predict(F_ds2_hgb), dtype=int)
        del bundle, F_ds2_hgb
        gc.collect()
    else:
        pred_hgb = _fit_predict_ds1_to_ds2(
            ROOT / "configs/ecg_hist_gb_rich.yaml", X_ds1, y_ds1, g_ds1, X_ds2, g_ds2
        )
    ds2_preds["ecg_hist_gb_90_rich"] = pred_hgb
    ds2_models["ecg_hist_gb_90_rich"] = {
        "config": "configs/ecg_hist_gb_rich.yaml",
        "bootstrap_ci": bootstrap_metric_ci(
            y_ds2, pred_hgb, groups=subjects_ds2, metrics=ecg_metrics,
            task="multiclass", labels=labels, macro_labels=macro_labels,
            n_boot=n_boot, seed=seed,
        ),
    }

    has_torch = importlib.util.find_spec("torch") is not None
    if include_cnn and has_torch:
        pred_cnn = _fit_predict_ds1_to_ds2(
            ROOT / "configs/ecg_cnn_calibrated.yaml", X_ds1, y_ds1, g_ds1, X_ds2, g_ds2
        )
        ds2_preds["ecg_cnn_calibrated"] = pred_cnn
        ds2_models["ecg_cnn_calibrated"] = {
            "config": "configs/ecg_cnn_calibrated.yaml",
            "bootstrap_ci": bootstrap_metric_ci(
                y_ds2, pred_cnn, groups=subjects_ds2, metrics=ecg_metrics,
                task="multiclass", labels=labels, macro_labels=macro_labels,
                n_boot=n_boot, seed=seed,
            ),
        }

    # Free single-lead raw DS1/DS2 before loading dual-lead batch to avoid RAM pressure
    del X_ds1, X_ds2, y_ds1, g_ds1
    gc.collect()

    ds1_dual, y1_d, g1_d = MITBIHDataset(
        subset="DS1", extra_leads=["secondary"], as_batch=True
    ).load()
    ds2_dual, y2_d, g2_d = MITBIHDataset(
        subset="DS2", extra_leads=["secondary"], as_batch=True
    ).load()
    assert np.array_equal(y2_d, y_ds2) and np.array_equal(g2_d, g_ds2)
    pred_dual = _fit_predict_ds1_to_ds2(
        ROOT / "configs/ecg_rf_dual_rich.yaml", ds1_dual, y1_d, g1_d, ds2_dual, g2_d
    )
    del ds1_dual, ds2_dual, y1_d, g1_d, y2_d, g2_d
    gc.collect()
    ds2_preds["ecg_rf_171_dual"] = pred_dual
    ds2_models["ecg_rf_171_dual"] = {
        "config": "configs/ecg_rf_dual_rich.yaml",
        "bootstrap_ci": bootstrap_metric_ci(
            y_ds2, pred_dual, groups=subjects_ds2, metrics=ecg_metrics,
            task="multiclass", labels=labels, macro_labels=macro_labels,
            n_boot=n_boot, seed=seed,
        ),
    }

    # Quantify cluster-level vs naive beat-level CI widths on DS2 HistGB
    naive_hgb = bootstrap_metric_ci(
        y_ds2, ds2_preds["ecg_hist_gb_90_rich"], groups=None, metrics=ecg_metrics,
        task="multiclass", labels=labels, macro_labels=macro_labels,
        n_boot=n_boot, seed=seed,
    )
    clust_hgb = ds2_models["ecg_hist_gb_90_rich"]["bootstrap_ci"]["metrics"]
    naive_vs_clust = {}
    for m in ("macro_f1", "f1_1"):
        cw = float(clust_hgb[m]["ci_high"] - clust_hgb[m]["ci_low"])
        nw = float(naive_hgb["metrics"][m]["ci_high"] - naive_hgb["metrics"][m]["ci_low"])
        naive_vs_clust[m] = {
            "clustered": clust_hgb[m],
            "naive": naive_hgb["metrics"][m],
            "cluster_ci_width": round(cw, 6),
            "naive_ci_width": round(nw, 6),
            "width_ratio": round(cw / nw, 2) if nw > 0 else None,
        }

    paired = {}
    pair_candidates = [
        ("rf90_vs_rf57", "ecg_rf_57_weighted", "ecg_rf_90_rich"),
        ("rf171_dual_vs_rf90", "ecg_rf_90_rich", "ecg_rf_171_dual"),
    ]
    if "ecg_cnn_calibrated" in ds2_preds:
        pair_candidates.append(("cnn_cal_vs_hist_gb90", "ecg_hist_gb_90_rich", "ecg_cnn_calibrated"))
    for pkey, ma, mb in pair_candidates:
        paired[pkey] = {
            m: paired_bootstrap_diff(
                y_ds2, ds2_preds[ma], ds2_preds[mb], groups=subjects_ds2,
                metric=m, task="multiclass", labels=labels, macro_labels=macro_labels,
                n_boot=n_boot, seed=seed,
            )
            for m in ("macro_f1", "f1_1")
        }

    return {
        "status": "ok",
        "dataset": "mitbih (DS1 nested CV and conventional DS2, one shared subject)",
        "protocol": CONVENTIONAL,
        "overlap": partition_overlap(DS1, DS2),
        "ds2_n_samples": int(len(y_ds2)),
        "ds2_n_patients": int(len(np.unique(subjects_ds2))),
        "n_boot": int(n_boot),
        "ds1_nested_cv": ds1_nested,
        "ds2_models": ds2_models,
        "naive_vs_clustered_hist_gb_ds2": naive_vs_clust,
        "ds2_paired_diffs": paired,
    }


def _plot_ci_row(ax, y_pos, stats, color, marker="o", label=None):
    est = float(stats["estimate"])
    lo = max(0.0, est - float(stats["ci_low"]))
    hi = max(0.0, float(stats["ci_high"]) - est)
    ax.errorbar(
        est, y_pos, xerr=[[lo], [hi]], fmt=marker, color=color,
        capsize=4, elinewidth=1.8, markersize=6, label=label,
    )
    ax.text(
        float(stats["ci_high"]) + 0.004, y_pos,
        f"{est:.3f} [{stats['ci_low']:.3f}, {stats['ci_high']:.3f}]",
        va="center", ha="left", fontsize=7.5, color="#1a202c",
    )


def plot_nested_bootstrap_summary(summary, path):
    """Render 2x2 Stage D summary figure covering CIs, cluster ratios, and nested gaps."""
    fig = Figure(figsize=(14.0, 9.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    # Panel A (Top-Left): Heart (ROC-AUC) & Bonn EEG S vs {F,N} (F1) 95% CIs
    ax_a = axes[0, 0]
    rows_a = []
    heart = summary.get("heart", {})
    if heart.get("status") == "ok":
        hm = heart["models"]
        rows_a.extend([
            ("Heart LogReg (ROC-AUC)", hm["logreg_default"]["bootstrap_ci"]["metrics"]["roc_auc"], "#2b6cb0"),
            ("Heart LogReg Nested (ROC-AUC)", hm["logreg_nested"]["bootstrap_ci"]["metrics"]["roc_auc"], "#d97706"),
            ("Heart RF (ROC-AUC)", hm["rf_default"]["bootstrap_ci"]["metrics"]["roc_auc"], "#2b6cb0"),
            ("Heart RF Nested (ROC-AUC)", hm["rf_nested"]["bootstrap_ci"]["metrics"]["roc_auc"], "#d97706"),
        ])
    eeg = summary.get("eeg", {})
    n_heart = len(rows_a)
    if eeg.get("status") == "ok":
        em = eeg["models"]
        rows_a.extend([
            ("EEG S vs {F,N} RF 21 (F1)", em["rf_21"]["bootstrap_ci"]["metrics"]["f1"], "#2b6cb0"),
            ("EEG S vs {F,N} RF 28 (F1)", em["rf_28"]["bootstrap_ci"]["metrics"]["f1"], "#2f855a"),
            ("EEG S vs {F,N} RF 28 Nested (F1)", em["rf_28_nested"]["bootstrap_ci"]["metrics"]["f1"], "#d97706"),
        ])
    if rows_a:
        y_vals = np.arange(len(rows_a))[::-1]
        for y_pos, (lbl, st, col) in zip(y_vals, rows_a):
            _plot_ci_row(ax_a, y_pos, st, col)
        if 0 < n_heart < len(rows_a):
            ax_a.axhline(len(rows_a) - n_heart - 0.5, color="#cbd5e0", linestyle="--", linewidth=1.0)
        lo_x = min(float(r[1]["ci_low"]) for r in rows_a)
        ax_a.set_yticks(y_vals)
        ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=8.5)
        ax_a.set_xlim(max(0.0, lo_x - 0.02), 1.095)
        ax_a.set_xlabel("Score estimate & 95% bootstrap CI", fontsize=9)
        ax_a.set_title("A. Heart & Bonn EEG (S vs {F,N}): 95% Bootstrap CIs", fontsize=10.5, pad=8)
        ax_a.grid(axis="x", alpha=0.3)
    else:
        ax_a.set_visible(False)

    # Panel B (Top-Right): MIT-BIH DS2 patient-clustered 95% CIs
    ax_b = axes[0, 1]
    ecg = summary.get("ecg", {})
    if ecg.get("status") == "ok":
        dm = ecg["ds2_models"]
        order = [
            ("ecg_rf_57_weighted", "ECG RF (57 base)"),
            ("ecg_rf_90_rich", "ECG RF (90 rich)"),
            ("ecg_hist_gb_90_rich", "HistGB balanced (90 rich)"),
            ("ecg_rf_171_dual", "ECG RF dual (171 rich)"),
            ("ecg_cnn_calibrated", "Hybrid 1D CNN cal."),
        ]
        avail = [(k, name) for k, name in order if k in dm]
        yb = np.arange(len(avail))[::-1]
        for i, (k, _) in enumerate(avail):
            st_macro = dm[k]["bootstrap_ci"]["metrics"]["macro_f1"]
            st_s = dm[k]["bootstrap_ci"]["metrics"]["f1_1"]
            _plot_ci_row(
                ax_b, yb[i] + 0.14, st_macro, "#2b6cb0", marker="o",
                label="Macro-F1 (N,S,V)" if i == 0 else None,
            )
            _plot_ci_row(
                ax_b, yb[i] - 0.14, st_s, "#c53030", marker="s",
                label="Class S F1" if i == 0 else None,
            )
        ax_b.set_yticks(yb)
        ax_b.set_yticklabels([name for _, name in avail], fontsize=8.5)
        ax_b.set_xlim(0.0, 1.15)
        ax_b.set_ylim(-0.55, len(avail) - 0.35)
        ax_b.set_xlabel("Conventional DS2 (21 unseen, 1 shared) and 95% clustered CI", fontsize=9)
        ax_b.set_title("B. MIT-BIH DS2: Patient-Clustered 95% Bootstrap CIs", fontsize=10.5, pad=26)
        ax_b.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            fontsize=8.5,
            frameon=False,
        )
        ax_b.grid(axis="x", alpha=0.3)
    else:
        ax_b.set_visible(False)

    # Panel C (Bottom-Left): Cluster vs. Naive 95% CI width inflation
    ax_c = axes[1, 0]
    width_items = []
    if eeg.get("status") == "ok":
        rc = eeg["naive_vs_clustered_rf28"]
        width_items.append((
            "Bonn EEG (S vs {F,N})\nRF 28 · F1",
            rc["naive_ci_width"], rc["cluster_ci_width"], rc["width_ratio"],
        ))
    if ecg.get("status") == "ok" and "naive_vs_clustered_hist_gb_ds2" in ecg:
        ec_nvc = ecg["naive_vs_clustered_hist_gb_ds2"]
        width_items.append((
            "MIT-BIH DS2\nHistGB · Macro-F1",
            ec_nvc["macro_f1"]["naive_ci_width"],
            ec_nvc["macro_f1"]["cluster_ci_width"],
            ec_nvc["macro_f1"]["width_ratio"],
        ))
        width_items.append((
            "MIT-BIH DS2\nHistGB · Class S F1",
            ec_nvc["f1_1"]["naive_ci_width"],
            ec_nvc["f1_1"]["cluster_ci_width"],
            ec_nvc["f1_1"]["width_ratio"],
        ))
    if width_items:
        xc = np.arange(len(width_items))
        wc = 0.34
        naive_ws = [it[1] for it in width_items]
        clust_ws = [it[2] for it in width_items]
        bars_n = ax_c.bar(xc - wc / 2.0, naive_ws, width=wc, color="#94a3b8", label="Naive row/beat bootstrap")
        bars_c = ax_c.bar(xc + wc / 2.0, clust_ws, width=wc, color="#d97706", label="Clustered (recording/patient)")
        for bar, val in zip(bars_n, naive_ws):
            ax_c.text(bar.get_x() + bar.get_width() / 2.0, val + 0.005, f"{val:.3f}",
                      ha="center", va="bottom", fontsize=7.5)
        for bar, val, (_, _, _, ratio) in zip(bars_c, clust_ws, width_items):
            txt = f"{val:.3f}\n({ratio:.1f}x)" if ratio else f"{val:.3f}"
            ax_c.text(bar.get_x() + bar.get_width() / 2.0, val + 0.005, txt,
                      ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        max_w = max(clust_ws + naive_ws)
        ax_c.set_ylim(0.0, max_w * 1.25 + 0.03)
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels([it[0] for it in width_items], fontsize=8.5)
        ax_c.set_ylabel("95% CI width (ci_high - ci_low)", fontsize=9)
        ax_c.set_title("C. Why clustering matters: Naive vs. Clustered CI widths", fontsize=10.5, pad=8)
        ax_c.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
        ax_c.grid(axis="y", alpha=0.3)
    else:
        ax_c.set_visible(False)

    # Panel D (Bottom-Right): Nested CV Inner Best vs Outer Unbiased CV
    ax_d = axes[1, 1]
    nest_items = []
    if heart.get("status") == "ok":
        for mkey, lbl in [("logreg_nested", "Heart LogReg\n(ROC-AUC)"), ("rf_nested", "Heart RF\n(ROC-AUC)")]:
            s = heart["models"][mkey]["cv_summary"]
            nest_items.append((lbl, s["inner_best_score"], s["roc_auc"], s["selection_gap"]))
    if eeg.get("status") == "ok":
        s = eeg["models"]["rf_28_nested"]["cv_summary"]
        nest_items.append(("Bonn S vs {F,N}\nRF 28 (F1)", s["inner_best_score"], s["f1"], s["selection_gap"]))
    if ecg.get("status") == "ok":
        s = ecg["ds1_nested_cv"]["cv_summary"]
        nest_items.append(("MIT-BIH DS1\nECG RF 90 (Macro-F1)", s["inner_best_score"], s["macro_f1"], s["selection_gap"]))
    if nest_items:
        xd = np.arange(len(nest_items))
        wd = 0.34
        in_vals = [it[1] for it in nest_items]
        out_vals = [it[2] for it in nest_items]
        ax_d.bar(xd - wd / 2.0, in_vals, width=wd, color="#63b3ed", label="Inner CV best")
        ax_d.bar(xd + wd / 2.0, out_vals, width=wd, color="#2b6cb0", label="Outer unbiased CV")
        for i, (_, inv, outv, gap) in enumerate(nest_items):
            ax_d.text(xd[i], max(inv, outv) + 0.008, f"gap {gap:+.3f}",
                      ha="center", va="bottom", fontsize=7.5)
        lo_d = max(0.0, min(in_vals + out_vals) - 0.08)
        ax_d.set_ylim(lo_d, 1.07)
        ax_d.set_xticks(xd)
        ax_d.set_xticklabels([it[0] for it in nest_items], fontsize=8.5)
        ax_d.set_ylabel("CV score", fontsize=9)
        ax_d.set_title("D. Nested CV selection optimism (Inner Best vs. Outer CV)", fontsize=10.5, pad=8)
        ax_d.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
        ax_d.grid(axis="y", alpha=0.3)
    else:
        ax_d.set_visible(False)

    fig.suptitle(
        "Stage D: Nested Cross-Validation & Cluster Bootstrap Confidence Intervals",
        fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run Stage D nested CV tuning and cluster bootstrap CIs across tasks."
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--tasks", nargs="+", choices=["heart", "eeg", "ecg"], default=["heart", "eeg", "ecg"])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--no-cnn", action="store_true")
    args = parser.parse_args(argv)

    summary = {"seed": int(args.seed), "n_boot": int(args.n_boot)}
    if "heart" in args.tasks:
        try:
            Xh, yh, _ = HeartDiseaseDataset().load()
            summary["heart"] = evaluate_heart_stage_d(
                Xh, yh, outer_splits=args.outer_splits, inner_splits=args.inner_splits,
                n_boot=args.n_boot, seed=args.seed,
            )
        except FileNotFoundError as exc:
            summary["heart"] = {"status": "skipped", "reason": str(exc)}

    if "eeg" in args.tasks:
        try:
            Xe, ye, ge = BonnEEGDataset(sets=["S", "F", "N"]).load()
            summary["eeg"] = evaluate_eeg_stage_d(
                Xe, ye, ge, outer_splits=args.outer_splits, inner_splits=args.inner_splits,
                n_boot=args.n_boot, seed=args.seed,
            )
            del Xe, ye, ge
            gc.collect()
        except FileNotFoundError as exc:
            summary["eeg"] = {"status": "skipped", "reason": str(exc)}

    if "ecg" in args.tasks:
        summary["ecg"] = evaluate_ecg_stage_d(
            n_boot=args.n_boot, seed=args.seed, include_cnn=not args.no_cnn,
            outer_splits=args.outer_splits, inner_splits=args.inner_splits,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "nested_bootstrap_summary.json"
    fig_path = args.out_dir / "nested_bootstrap_ci.png"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_nested_bootstrap_summary(summary, fig_path)

    print(f"Saved JSON summary to {json_path}")
    print(f"Saved summary figure to {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
