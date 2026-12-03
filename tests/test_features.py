import importlib.util
from pathlib import Path

import numpy as np

from biomed.features import BandPowerFeatures, CombinedFeatures, StatsFeatures


def make_signals(n=20, length=178, seed=0):
    return np.random.default_rng(seed).normal(size=(n, length))


def test_stats_shape_and_names():
    f = StatsFeatures()
    out = f.transform(make_signals())
    assert out.shape == (20, len(f.feature_names))
    assert np.isfinite(out).all()


def test_relative_band_power_is_a_fraction():
    f = BandPowerFeatures()
    out = f.transform(make_signals())
    rel_idx = [i for i, n in enumerate(f.feature_names) if n.endswith("_rel")]
    rel = out[:, rel_idx]
    assert (rel >= 0).all()
    assert (rel.sum(axis=1) <= 1.0001).all()


def test_scaling_changes_absolute_but_not_relative_power():
    f = BandPowerFeatures()
    X = make_signals()
    a, b = f.transform(X), f.transform(2 * X)
    abs_idx = [i for i, n in enumerate(f.feature_names) if n.endswith("_abs")]
    rel_idx = [i for i, n in enumerate(f.feature_names) if n.endswith("_rel")]
    assert np.allclose(b[:, abs_idx], 4 * a[:, abs_idx])
    assert np.allclose(b[:, rel_idx], a[:, rel_idx], atol=1e-6)


def test_combined_features_concatenate():
    c = CombinedFeatures([StatsFeatures(), BandPowerFeatures()])
    out = c.transform(make_signals())
    assert out.shape == (20, 21)
    assert len(c.feature_names) == 21


def test_band_power_custom_bands_gamma_variants():
    capped = BandPowerFeatures(
        fs=173.61,
        nperseg=128,
        bands={"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
               "beta": (13, 30), "gamma": (30, 40)},
    )
    no_gamma = BandPowerFeatures(
        fs=173.61,
        nperseg=128,
        bands={"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
               "beta": (13, 30)},
    )
    X = make_signals(n=10)
    assert capped.transform(X).shape == (10, 11)
    assert no_gamma.transform(X).shape == (10, 9)
    assert "gamma_abs" not in no_gamma.feature_names


def test_run_gamma_ablation_synthetic():
    path = Path(__file__).resolve().parents[1] / "scripts" / "ablate_eeg_gamma.py"
    spec = importlib.util.spec_from_file_location("ablate_eeg_gamma", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(0)
    n_groups, per = 24, 4
    y = np.repeat([1, 2] * (n_groups // 2), per)
    groups = np.repeat([f"rec{i}" for i in range(n_groups)], per)
    scale = np.where(y == 1, 4.0, 1.0)[:, None]
    X = rng.normal(size=(len(y), 178)) * scale

    payload = mod.run_gamma_ablation(
        X, y, groups, models=("logreg",), n_splits=3, seed=42
    )
    assert [r["variant"] for r in payload["results"]] == [
        "default_30_60", "gamma_30_40", "no_gamma"
    ]
    for r in payload["results"]:
        assert {"f1_mean", "f1_std", "roc_auc_mean", "roc_auc_std", "n_features"} <= set(r)
        assert 0.0 <= r["f1_mean"] <= 1.0
        assert r["f1_std"] >= 0.0
