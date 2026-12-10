import sys
import types

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from biomed.explain import (
    cv_permutation_importance,
    make_class_f1_scorer,
    make_macro_f1_scorer,
    permutation_importance_multi,
    permutation_importance_table,
    plot_importance,
    shap_tree_importance,
)
from biomed.features import (
    BandPowerFeatures,
    CombinedFeatures,
    ECGBeatFeatures,
    ECGBeatRichFeatures,
    ECGRhythmFeatures,
    StatsFeatures,
)


def _make_heldout_binary(seed=0):
    rng = np.random.default_rng(seed)
    n_tr, n_te = 160, 100
    y_tr = np.array([0, 1] * (n_tr // 2))
    y_te = np.array([0, 1] * (n_te // 2))

    X_tr = rng.normal(size=(n_tr, 4))
    X_te = rng.normal(size=(n_te, 4))
    X_tr[:, 0] += y_tr * 3.5
    X_te[:, 0] += y_te * 3.5
    groups_te = np.repeat([f"rec_{i}" for i in range(n_te // 5)], 5)
    names = ["signal", "noise_1", "noise_2", "noise_3"]
    return X_tr, y_tr, X_te, y_te, groups_te, names


def test_permutation_importance_table_shape_order_and_informative_ranking():
    X_tr, y_tr, X_te, y_te, groups_te, names = _make_heldout_binary()

    rf = RandomForestClassifier(n_estimators=30, random_state=42).fit(X_tr, y_tr)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X_tr, y_tr)

    for model in (rf, lr):
        df = permutation_importance_table(
            model,
            X_te,
            y_te,
            names,
            scoring="f1",
            n_repeats=5,
            random_state=42,
            groups=groups_te,
        )
        assert list(df.columns) == ["feature", "mean", "std"]
        assert len(df) == len(names)
        assert df["mean"].is_monotonic_decreasing
        assert df.loc[0, "feature"] == "signal"
        assert df.loc[0, "mean"] > df.loc[1:, "mean"].max()


def test_permutation_importance_multiclass_macro_and_class_scorers():
    rng = np.random.default_rng(7)
    n_tr, n_te = 240, 160
    y_tr = np.tile([0, 1, 2, 3], n_tr // 4)
    y_te = np.tile([0, 1, 2, 3], n_te // 4)

    def make_features(y):
        X = rng.normal(0.0, 0.35, size=(len(y), 4))
        X[:, 0] += (y == 2) * 3.5
        X[:, 1] += (y == 1) * 3.5
        X[:, 2] += (y == 3) * 3.5
        # Column 3 is pure noise
        return X

    X_tr, X_te = make_features(y_tr), make_features(y_te)
    names = ["f_class2", "f_class1", "f_class3", "pure_noise"]
    clf = HistGradientBoostingClassifier(max_iter=50, random_state=42).fit(X_tr, y_tr)

    scorers = {
        "macro_nsv": make_macro_f1_scorer([0, 1, 2]),
        "class_1": make_class_f1_scorer(1),
    }
    multi = permutation_importance_multi(
        clf, X_te, y_te, names, scorings=scorers, n_repeats=5, random_state=42
    )
    assert set(multi) == {"macro_nsv", "class_1"}

    df_macro = multi["macro_nsv"]
    df_c1 = multi["class_1"]
    assert df_macro["mean"].is_monotonic_decreasing
    assert df_c1["mean"].is_monotonic_decreasing
    assert df_c1.loc[0, "feature"] == "f_class1"
    c1_noise = df_c1.loc[df_c1["feature"] == "pure_noise", "mean"].iloc[0]
    assert df_c1.loc[0, "mean"] > c1_noise

    single_c1 = permutation_importance_table(
        clf, X_te, y_te, names, scoring=scorers["class_1"], n_repeats=5, random_state=42
    )
    assert list(single_c1["feature"]) == list(df_c1["feature"])
    assert np.allclose(single_c1["mean"], df_c1["mean"])


def test_cv_permutation_importance_grouped_and_ungrouped():
    rng = np.random.default_rng(11)
    n_groups, per = 20, 6
    y_g = np.array([0, 1] * (n_groups // 2))
    y = np.repeat(y_g, per)
    groups = np.repeat([f"rec_{i}" for i in range(n_groups)], per)
    X = rng.normal(size=(len(y), 4))
    X[:, 2] += y * 3.0
    names = ["noise_a", "noise_b", "driver", "noise_c"]

    df_grouped = cv_permutation_importance(
        lambda: RandomForestClassifier(n_estimators=25, random_state=42),
        X,
        y,
        names,
        groups=groups,
        n_splits=4,
        seed=42,
        grouped=True,
        scoring="f1",
        n_repeats=3,
        random_state=42,
    )
    assert list(df_grouped.columns) == ["feature", "mean", "std"]
    assert df_grouped.loc[0, "feature"] == "driver"

    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    X_nan[5, 2] = np.nan
    df_ungrouped = cv_permutation_importance(
        lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=25, random_state=42),
        ),
        X_nan,
        y,
        names,
        groups=None,
        n_splits=4,
        seed=42,
        grouped=False,
        scoring="f1",
        n_repeats=3,
        random_state=42,
    )
    assert df_ungrouped.loc[0, "feature"] == "driver"


def test_plot_importance_writes_png(tmp_path):
    import pandas as pd

    df = pd.DataFrame({
        "feature": ["feat_a", "feat_b", "feat_c", "feat_d"],
        "mean": [0.25, 0.12, 0.01, -0.02],
        "std": [0.03, 0.02, 0.01, 0.01],
    })
    out_path = tmp_path / "nested" / "importance.png"
    returned = plot_importance(df, "Synthetic Importance", out_path, top_n=3)
    assert returned == out_path
    assert out_path.exists()
    assert out_path.stat().st_size > 1000


def test_shap_tree_importance_skips_gracefully_and_handles_mock(monkeypatch):
    X_tr, y_tr, X_te, _, _, names = _make_heldout_binary()
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_tr, y_tr)
    hgb = HistGradientBoostingClassifier(max_iter=10, random_state=42).fit(X_tr, y_tr)

    # Unsupported model skips cleanly
    df_hgb, msg_hgb = shap_tree_importance(hgb, X_te, names)
    assert df_hgb is None
    assert "HistGradientBoostingClassifier" in msg_hgb

    # Missing shap skips cleanly
    monkeypatch.setitem(sys.modules, "shap", None)
    df_missing, msg_missing = shap_tree_importance(rf, X_te, names)
    assert df_missing is None
    assert "shap" in msg_missing.lower()
    assert "explain" in msg_missing

    # Mocked shap module (3D ndarray output)
    class FakeExplainer3D:
        def __init__(self, model):
            self.model = model

        def shap_values(self, X):
            vals = np.zeros((len(X), X.shape[1], 2), dtype=float)
            vals[:, 0, :] = 0.8
            vals[:, 1, :] = 0.2
            return vals

    fake_shap_3d = types.ModuleType("shap")
    fake_shap_3d.TreeExplainer = FakeExplainer3D
    monkeypatch.setitem(sys.modules, "shap", fake_shap_3d)
    df_3d, msg_3d = shap_tree_importance(rf, X_te, names, max_samples=25, random_state=42)
    assert df_3d is not None
    assert list(df_3d.columns) == ["feature", "mean_abs_shap"]
    assert df_3d["mean_abs_shap"].is_monotonic_decreasing
    assert df_3d.loc[0, "feature"] == "signal"
    assert "25 samples" in msg_3d

    # Mocked shap module (legacy list-of-arrays output)
    class FakeExplainerList:
        def __init__(self, model):
            self.model = model

        def shap_values(self, X):
            a = np.zeros((len(X), X.shape[1]), dtype=float)
            a[:, 2] = 0.9
            return [a, -a]

    fake_shap_list = types.ModuleType("shap")
    fake_shap_list.TreeExplainer = FakeExplainerList
    monkeypatch.setitem(sys.modules, "shap", fake_shap_list)
    df_list, _ = shap_tree_importance(rf, X_te, names, max_samples=200)
    assert df_list.loc[0, "feature"] == "noise_2"


def test_feature_names_match_column_counts():
    rng = np.random.default_rng(0)
    X_eeg = rng.normal(size=(8, 178))
    fe_eeg = CombinedFeatures([StatsFeatures(), BandPowerFeatures()])
    out_eeg = fe_eeg.transform(X_eeg)
    assert len(fe_eeg.feature_names) == out_eeg.shape[1] == 21

    X_ecg = np.hstack([rng.normal(size=(8, 200)), np.full((8, 2), 300.0)])
    groups = np.repeat(["rec0", "rec1"], 4)
    for cls, expected in [
        (ECGBeatFeatures, 57),
        (ECGBeatRichFeatures, 90),
        (ECGRhythmFeatures, 15),
    ]:
        fe = cls()
        out = fe.transform(X_ecg, groups)
        assert len(fe.feature_names) == out.shape[1] == expected


def test_permutation_importance_validation_errors():
    X_tr, y_tr, X_te, y_te, _, names = _make_heldout_binary()
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_tr, y_tr)

    with pytest.raises(ValueError, match="feature_names"):
        permutation_importance_table(rf, X_te, y_te, names[:-1])
    with pytest.raises(ValueError, match="groups"):
        permutation_importance_table(rf, X_te, y_te, names, groups=np.arange(len(y_te) - 1))
    with pytest.raises(ValueError, match="scorings"):
        permutation_importance_multi(rf, X_te, y_te, names, scorings={})
