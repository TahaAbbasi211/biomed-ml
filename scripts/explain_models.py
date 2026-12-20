"""Generate held-out permutation importance figures and JSON summary."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import BonnEEGDataset, HeartDiseaseDataset, MITBIHDataset  # noqa: E402
from biomed.datasets.mitbih import DS1  # noqa: E402
from biomed.evaluation import compute_metrics  # noqa: E402
from biomed.explain import (  # noqa: E402
    cv_permutation_importance,
    make_class_f1_scorer,
    make_macro_f1_scorer,
    permutation_importance_multi,
    plot_importance,
    shap_tree_importance,
)
from biomed.inference import load_bundle  # noqa: E402
from biomed.pipeline import (  # noqa: E402
    load_config,
    make_feature_factory,
    make_model_factory,
    make_target,
)


def _format_top_features(df, top_n):
    rows = []
    for _, row in df.head(int(top_n)).iterrows():
        rows.append({
            "feature": str(row["feature"]),
            "mean": round(float(row["mean"]), 6),
            "std": round(float(row["std"]), 6),
        })
    return rows


def explain_eeg(out_dir, n_repeats=5, seed=42, top_n=15):
    """Compute held-out 5-fold grouped-CV permutation importance for Bonn EEG RF."""
    try:
        dataset = BonnEEGDataset()
        X, y, groups = dataset.load()
    except FileNotFoundError as exc:
        return {
            "status": "skipped",
            "reason": f"EEG raw data unavailable: {exc}",
        }

    cfg = load_config(ROOT / "configs" / "eeg_rf.yaml")
    target = make_target(cfg, y)
    fe = make_feature_factory(cfg, dataset)()
    F = fe.transform(X, groups)
    feature_names = list(fe.feature_names)
    model_factory = make_model_factory(cfg)

    cv_cfg = cfg.get("cv", {})
    n_splits = int(cv_cfg.get("n_splits", 5))
    cv_seed = int(cv_cfg.get("seed", 42))

    # Important: compute permutation importance strictly on held-out CV folds,
    # never using models/eeg_random_forest.joblib (which was fit on all Bonn data).
    df = cv_permutation_importance(
        model_factory,
        F,
        target,
        feature_names,
        groups=groups,
        n_splits=n_splits,
        seed=cv_seed,
        grouped=True,
        scoring="f1",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )

    # Check optional SHAP on a fold-0 model (gracefully skipped if shap is absent).
    tr0, te0 = next(
        StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
        .split(F, target, groups)
    )
    rf_fold0 = model_factory().fit(F[tr0], target[tr0])
    _, shap_msg = shap_tree_importance(
        rf_fold0, F[te0], feature_names, max_samples=500, random_state=seed
    )

    fig_name = "explain_eeg_importance.png"
    plot_importance(
        df,
        "EEG seizure detection (RF, 5-fold grouped CV held-out folds)",
        Path(out_dir) / fig_name,
        top_n=top_n,
        xlabel="F1 drop on held-out folds (5-fold grouped CV, mean ± fold std)",
    )
    return {
        "status": "ok",
        "model": "random_forest (configs/eeg_rf.yaml; excludes full-data demo bundle)",
        "evaluation": f"{n_splits}-fold StratifiedGroupKFold (seed={cv_seed})",
        "scoring": "f1 (binary seizure class)",
        "n_samples": int(len(target)),
        "n_features": int(len(feature_names)),
        "subsampled": False,
        "figure": fig_name,
        "shap_status": shap_msg,
        "top_features": _format_top_features(df, top_n),
    }


def explain_ecg(out_dir, n_repeats=5, seed=42, top_n=15, max_samples=None):
    """Compute conventional DS2 permutation importance (macro-F1 N,S,V and class S F1)."""
    bundle_path = ROOT / "models" / "ecg_hist_gb_rich_ds1_cv.joblib"
    if not bundle_path.exists():
        reason = f"Missing DS1-trained ECG model bundle: {bundle_path}"
        return {
            "ecg_macro_nsv": {"status": "skipped", "reason": reason},
            "ecg_class_S": {"status": "skipped", "reason": reason},
        }

    try:
        X_ds2, y_ds2, g_ds2 = MITBIHDataset(subset="DS2").load()
    except FileNotFoundError as exc:
        reason = f"MIT-BIH DS2 raw data unavailable: {exc}"
        return {
            "ecg_macro_nsv": {"status": "skipped", "reason": reason},
            "ecg_class_S": {"status": "skipped", "reason": reason},
        }

    if not set(map(str, g_ds2)).isdisjoint(DS1):
        raise RuntimeError("DS1 records leaked into DS2 evaluation set.")

    bundle = load_bundle(bundle_path)
    features = bundle["features"]
    model = bundle["model"]
    F_ds2 = features.transform(X_ds2, g_ds2)
    feature_names = list(features.feature_names)

    total_n = int(len(y_ds2))
    subsampled = False
    if max_samples is not None and int(max_samples) < total_n:
        idx, _ = next(
            StratifiedShuffleSplit(
                n_splits=1, train_size=int(max_samples), random_state=seed
            ).split(F_ds2, y_ds2)
        )
        idx = np.sort(idx)
        F_eval, y_eval, g_eval = F_ds2[idx], y_ds2[idx], g_ds2[idx]
        subsampled = True
    else:
        F_eval, y_eval, g_eval = F_ds2, y_ds2, g_ds2

    pred = model.predict(F_eval)
    base_metrics = compute_metrics(
        y_eval, pred, task="multiclass", labels=[0, 1, 2, 3], macro_labels=[0, 1, 2]
    )

    scorers = {
        "macro_f1_nsv": make_macro_f1_scorer([0, 1, 2]),
        "f1_class_S": make_class_f1_scorer(1),
    }
    tables = permutation_importance_multi(
        model,
        F_eval,
        y_eval,
        feature_names,
        scorings=scorers,
        n_repeats=n_repeats,
        random_state=seed,
        groups=g_eval,
        n_jobs=1,
    )

    _, shap_msg = shap_tree_importance(
        model, F_eval[:100], feature_names, max_samples=100, random_state=seed
    )

    df_macro = tables["macro_f1_nsv"]
    df_s = tables["f1_class_S"]

    fig_macro = "explain_ecg_importance.png"
    fig_s = "explain_ecg_class_S.png"
    plot_importance(
        df_macro,
        "ECG arrhythmia (HistGB 90-rich, DS1 -> conventional DS2)",
        Path(out_dir) / fig_macro,
        top_n=top_n,
        xlabel="Macro-F1 (N, S, V) drop on conventional DS2 (mean ± repeat std)",
    )
    plot_importance(
        df_s,
        "ECG Class S (Supraventricular) importance (HistGB 90-rich, DS1 -> DS2)",
        Path(out_dir) / fig_s,
        top_n=top_n,
        xlabel="Class S F1 drop on conventional DS2 (mean ± repeat std)",
    )

    common = {
        "status": "ok",
        "model": "hist_gb balanced 90-rich (models/ecg_hist_gb_rich_ds1_cv.joblib)",
        "evaluation": "DS1 -> conventional DS2 (21 unseen subjects, 1 shared)",
        "n_samples": int(len(y_eval)),
        "total_ds2_samples": total_n,
        "n_features": int(len(feature_names)),
        "subsampled": subsampled,
        "shap_status": shap_msg,
    }
    return {
        "ecg_macro_nsv": {
            **common,
            "scoring": "macro_f1 over [N, S, V]",
            "baseline_score": round(float(base_metrics["macro_f1"]), 6),
            "figure": fig_macro,
            "top_features": _format_top_features(df_macro, top_n),
        },
        "ecg_class_S": {
            **common,
            "scoring": "f1 for class S (label 1)",
            "baseline_score": round(float(base_metrics["f1_1"]), 6),
            "figure": fig_s,
            "top_features": _format_top_features(df_s, top_n),
        },
    }


def explain_heart(out_dir, n_repeats=5, seed=42, top_n=15):
    """Compute held-out 5-fold stratified-CV permutation importance for Heart RF."""
    try:
        dataset = HeartDiseaseDataset()
        X, y, _ = dataset.load()
    except FileNotFoundError as exc:
        return {
            "status": "skipped",
            "reason": f"Heart disease CSV unavailable: {exc}",
        }

    cfg = load_config(ROOT / "configs" / "heart_rf.yaml")
    target = make_target(cfg, y)
    feature_names = list(dataset.feature_names)
    model_factory = make_model_factory(cfg)

    cv_cfg = cfg.get("cv", {})
    n_splits = int(cv_cfg.get("n_splits", 5))
    cv_seed = int(cv_cfg.get("seed", 42))

    df = cv_permutation_importance(
        model_factory,
        X,
        target,
        feature_names,
        groups=None,
        n_splits=n_splits,
        seed=cv_seed,
        grouped=False,
        scoring="f1",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )

    _, shap_msg = shap_tree_importance(
        model_factory(), X[:20], feature_names, max_samples=20, random_state=seed
    )

    fig_name = "explain_heart_importance.png"
    plot_importance(
        df,
        "Heart disease (RF, 5-fold stratified CV held-out folds)",
        Path(out_dir) / fig_name,
        top_n=top_n,
        xlabel="F1 drop on held-out folds (5-fold stratified CV, mean ± fold std)",
    )
    return {
        "status": "ok",
        "model": "random_forest + heart_tabular (configs/heart_rf.yaml)",
        "evaluation": f"{n_splits}-fold StratifiedKFold (seed={cv_seed})",
        "scoring": "f1 (binary heart disease target)",
        "n_samples": int(len(target)),
        "n_features": int(len(feature_names)),
        "subsampled": False,
        "figure": fig_name,
        "shap_status": shap_msg,
        "top_features": _format_top_features(df, top_n),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compute held-out permutation importance for biomed-ml models."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["eeg", "ecg", "heart"],
        default=["eeg", "ecg", "heart"],
        help="Tasks to explain (default: all three).",
    )
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument(
        "--max-ecg-samples",
        type=int,
        default=None,
        help="Optional stratified subsample size for DS2 beats (default: all DS2 beats).",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": int(args.seed),
        "n_repeats": int(args.n_repeats),
        "top_n": int(args.top_n),
        "tasks": {},
    }

    if "eeg" in args.tasks:
        summary["tasks"]["eeg"] = explain_eeg(
            args.out_dir, n_repeats=args.n_repeats, seed=args.seed, top_n=args.top_n
        )
    if "ecg" in args.tasks:
        summary["tasks"].update(
            explain_ecg(
                args.out_dir,
                n_repeats=args.n_repeats,
                seed=args.seed,
                top_n=args.top_n,
                max_samples=args.max_ecg_samples,
            )
        )
    if "heart" in args.tasks:
        summary["tasks"]["heart"] = explain_heart(
            args.out_dir, n_repeats=args.n_repeats, seed=args.seed, top_n=args.top_n
        )

    summary_path = args.out_dir / "explain_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for name, info in summary["tasks"].items():
        print(f"[{name}] status={info['status']}")
        if info["status"] != "ok":
            print(f"  reason: {info.get('reason')}")
            continue
        print(f"  eval: {info['evaluation']} | n={info['n_samples']} | figure={info['figure']}")
        if "baseline_score" in info:
            print(f"  baseline {info['scoring']}: {info['baseline_score']:.4f}")
        print(f"  shap: {info['shap_status']}")
        for rank, row in enumerate(info["top_features"][:5], start=1):
            print(f"    {rank}. {row['feature']}: {row['mean']:.4f} ± {row['std']:.4f}")
    print(f"Saved summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
