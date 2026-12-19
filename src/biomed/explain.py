"""Held-out model explainability utilities (permutation importance and optional TreeSHAP)."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .evaluation._split import feature_context, fit_model, prepare_split_features


def make_macro_f1_scorer(macro_labels):
    """Build a macro-F1 scorer restricted to the configured label subset."""
    labels = [int(c) for c in macro_labels]
    if not labels:
        raise ValueError("macro_labels must be non-empty.")
    return make_scorer(
        f1_score,
        labels=labels,
        average="macro",
        zero_division=0,
    )


def make_class_f1_scorer(class_label):
    """Build a scorer computing the F1 score for a single target class."""
    return make_scorer(
        f1_score,
        labels=[int(class_label)],
        average="macro",
        zero_division=0,
    )


def _validate_inputs(X, y, feature_names, groups=None):
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix X, got {X_arr.ndim}D.")
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"Expected 1D target array y, got {y_arr.ndim}D.")
    if len(X_arr) != len(y_arr):
        raise ValueError(
            f"Length mismatch: X has {len(X_arr)} rows, y has {len(y_arr)}."
        )
    names = list(feature_names)
    if len(names) != X_arr.shape[1]:
        raise ValueError(
            f"feature_names length ({len(names)}) does not match X columns ({X_arr.shape[1]})."
        )
    if groups is not None:
        g_arr = np.asarray(groups)
        if len(g_arr) != len(y_arr):
            raise ValueError(
                f"Length mismatch: groups has {len(g_arr)} entries, y has {len(y_arr)}."
            )
    return X_arr, y_arr, names


def _build_importance_df(names, means, stds):
    df = pd.DataFrame({
        "feature": list(names),
        "mean": np.asarray(means, dtype=float),
        "std": np.asarray(stds, dtype=float),
    })
    return df.sort_values("mean", ascending=False, kind="mergesort").reset_index(drop=True)


def permutation_importance_table(model, X, y, feature_names, scoring="f1",
                                 n_repeats=5, random_state=42, groups=None,
                                 n_jobs=1):
    """Compute held-out permutation importance as a sorted DataFrame.

    Parameters `X` and `y` must be held-out (validation or unseen test) data,
    never the training data used to fit `model`. `groups` is accepted and
    length-validated for consistency with grouped biomedical datasets while
    column permutation runs via `sklearn.inspection.permutation_importance`.
    """
    X_arr, y_arr, names = _validate_inputs(X, y, feature_names, groups=groups)
    res = permutation_importance(
        model,
        X_arr,
        y_arr,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return _build_importance_df(names, res.importances_mean, res.importances_std)


def permutation_importance_multi(model, X, y, feature_names, scorings,
                                 n_repeats=5, random_state=42, groups=None,
                                 n_jobs=1):
    """Compute permutation importance for multiple scorers in a single pass."""
    if not isinstance(scorings, dict) or not scorings:
        raise ValueError("scorings must be a non-empty dict of {name: scorer}.")
    X_arr, y_arr, names = _validate_inputs(X, y, feature_names, groups=groups)
    res = permutation_importance(
        model,
        X_arr,
        y_arr,
        scoring=scorings,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return {
        key: _build_importance_df(
            names,
            res[key].importances_mean,
            res[key].importances_std,
        )
        for key in scorings
    }


def cv_permutation_importance(model_factory, X, y, feature_names, groups=None,
                              n_splits=5, seed=42, grouped=True,
                              scoring="f1", n_repeats=5, random_state=42,
                              feature_factory=None, n_jobs=1, feature_groups=None):
    """Fit models per CV fold and aggregate permutation importance on held-out folds.

    Ensures importance is never measured on training samples. When `feature_factory`
    is None, `X` must be a 2D feature matrix matching `feature_names`.
    """
    y_arr = np.asarray(y)
    names = list(feature_names)
    groups_arr = None if groups is None else np.asarray(groups)
    if groups_arr is not None and len(groups_arr) != len(y_arr):
        raise ValueError(
            f"Length mismatch: groups has {len(groups_arr)} entries, y has {len(y_arr)}."
        )

    use_grouped = bool(grouped and groups_arr is not None)
    records = feature_context(groups_arr, feature_groups, len(y_arr))
    if feature_factory is None:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix X, got {X_arr.ndim}D.")
        if len(X_arr) != len(y_arr):
            raise ValueError(
                f"Length mismatch: X has {len(X_arr)} rows, y has {len(y_arr)}."
            )
        if len(names) != X_arr.shape[1]:
            raise ValueError(
                f"feature_names length ({len(names)}) does not match X columns ({X_arr.shape[1]})."
            )
        X_data = X_arr
        split_target = X_arr
    else:
        X_data = X
        split_target = np.zeros(len(y_arr))

    if use_grouped:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        splits = splitter.split(split_target, y_arr, groups_arr)
    else:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        splits = splitter.split(split_target, y_arr)

    fold_means = []
    last_stds = None
    for fold_idx, (tr, te) in enumerate(splits):
        if use_grouped:
            assert set(groups_arr[tr]).isdisjoint(groups_arr[te]), "group leakage!"
        model = model_factory()
        X_tr, X_te = prepare_split_features(
            feature_factory, X_data, y_arr, records, tr, te, model
        )
        X_te_arr = np.asarray(X_te, dtype=float)
        if X_te_arr.ndim != 2 or X_te_arr.shape[1] != len(names):
            raise ValueError(
                f"feature_names length ({len(names)}) does not match extracted columns ({X_te_arr.shape[1]})."
            )
        g_tr = None if groups_arr is None else groups_arr[tr]
        fit_model(model, X_tr, y_arr[tr], g_tr)
        res = permutation_importance(
            model,
            X_te_arr,
            y_arr[te],
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state + fold_idx,
            n_jobs=n_jobs,
        )
        fold_means.append(res.importances_mean)
        last_stds = res.importances_std

    if not fold_means:
        raise ValueError("No cross-validation folds were produced.")
    stacked = np.vstack(fold_means)
    means = stacked.mean(axis=0)
    stds = stacked.std(axis=0, ddof=1) if len(fold_means) > 1 else last_stds
    return _build_importance_df(names, means, stds)


def plot_importance(df, title, path, top_n=15,
                    xlabel="Permutation importance (score drop)"):
    """Save a horizontal bar chart with error bars for top-N feature importances."""
    required = {"feature", "mean", "std"}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"Importance DataFrame missing columns: {missing}")
    if df.empty:
        raise ValueError("Cannot plot an empty importance DataFrame.")
    if int(top_n) < 1:
        raise ValueError("top_n must be >= 1.")

    sub = (
        df.sort_values("mean", ascending=False, kind="mergesort")
        .head(int(top_n))
        .iloc[::-1]
        .reset_index(drop=True)
    )
    y_pos = np.arange(len(sub))
    means = sub["mean"].to_numpy(dtype=float)
    stds = sub["std"].to_numpy(dtype=float)
    colors = ["#2b6cb0" if v >= 0 else "#a0aec0" for v in means]

    fig = Figure(figsize=(8.5, max(3.5, 0.38 * len(sub) + 1.4)))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.barh(y_pos, means, xerr=stds, capsize=3, color=colors, alpha=0.9)
    ax.axvline(0.0, color="#4a5568", linewidth=0.9, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["feature"].tolist())
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def shap_tree_importance(model, X, feature_names, max_samples=500, random_state=42):
    """Optional TreeSHAP global importance for RandomForestClassifier only.

    Lazily imports `shap`. Returns `(DataFrame, message)` on success or
    `(None, skip_reason)` if `model` is unsupported or `shap` is not installed.
    """
    if not isinstance(model, RandomForestClassifier):
        return (
            None,
            f"SHAP TreeExplainer helper only supports RandomForestClassifier "
            f"(got {type(model).__name__}); skipping SHAP.",
        )

    try:
        import shap
    except ImportError:
        return (
            None,
            'Optional dependency "shap" is not installed. '
            'Install with: pip install -e ".[explain]". Skipping SHAP.',
        )

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix X, got {X_arr.ndim}D.")
    names = list(feature_names)
    if len(names) != X_arr.shape[1]:
        raise ValueError(
            f"feature_names length ({len(names)}) does not match X columns ({X_arr.shape[1]})."
        )

    if len(X_arr) > int(max_samples):
        rng = np.random.default_rng(random_state)
        idx = np.sort(rng.choice(len(X_arr), size=int(max_samples), replace=False))
        X_sub = X_arr[idx]
    else:
        X_sub = X_arr

    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(X_sub)
    vals = getattr(vals, "values", vals)

    if isinstance(vals, list):
        per_class = [np.abs(np.asarray(v, dtype=float)).mean(axis=0) for v in vals]
        mean_abs = np.mean(per_class, axis=0)
    else:
        arr = np.abs(np.asarray(vals, dtype=float))
        if arr.ndim == 3:
            mean_abs = arr.mean(axis=(0, 2))
        elif arr.ndim == 2:
            mean_abs = arr.mean(axis=0)
        else:
            raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")

    df = (
        pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs.astype(float)})
        .sort_values("mean_abs_shap", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    return df, f"Computed TreeSHAP on {len(X_sub)} samples."
