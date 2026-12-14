import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from biomed import pipeline
from biomed.datasets import BonnEEGDataset
from biomed.datasets.eeg_bonn import SET_TO_LABEL
from biomed.features import (
    BandPowerFeatures,
    CombinedFeatures,
    EEGComplexityFeatures,
    StatsFeatures,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_bonn_tree(root, sets=("S", "F", "N", "O", "Z"), n_recs=2, n_segs=2, seed=0):
    rng = np.random.default_rng(seed)
    n_samples = n_segs * 178
    t = np.arange(n_samples) / 173.61
    for s in sets:
        folder = root / s
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n_recs):
            if s == "S":
                sig = 80.0 * np.sin(2.0 * np.pi * 6.0 * t + i) + rng.normal(0.0, 5.0, size=n_samples)
            elif s == "F":
                sig = 25.0 * np.sin(2.0 * np.pi * 10.0 * t + i) + rng.normal(0.0, 12.0, size=n_samples)
            else:
                sig = 10.0 * np.sin(2.0 * np.pi * 8.0 * t + i) + rng.normal(0.0, 8.0, size=n_samples)
            np.savetxt(folder / f"rec_{i:02d}.txt", sig)


def test_bonn_dataset_sets_filtering_and_validation(tmp_path):
    _write_synthetic_bonn_tree(tmp_path, sets=("S", "F", "N", "O", "Z"), n_recs=2, n_segs=2, seed=1)

    X_def, y_def, g_def = BonnEEGDataset(root=tmp_path).load()
    X_none, y_none, g_none = BonnEEGDataset(root=tmp_path, sets=None).load()
    X_all, y_all, g_all = BonnEEGDataset(root=tmp_path, sets="all").load()

    assert X_def.shape == (20, 178)
    assert set(y_def.tolist()) == {1, 2, 3, 4, 5}
    assert np.array_equal(X_def, X_none)
    assert np.array_equal(y_def, y_none)
    assert np.array_equal(g_def, g_none)
    assert np.array_equal(X_def, X_all)
    assert np.array_equal(y_def, y_all)
    assert np.array_equal(g_def, g_all)

    X_fn, y_fn, g_fn = BonnEEGDataset(root=tmp_path, sets=["S", "F", "N"]).load()
    X_perm, y_perm, g_perm = BonnEEGDataset(root=tmp_path, sets=["n", "f", "s", "S"]).load()
    X_named, y_named, g_named = BonnEEGDataset(
        root=tmp_path, sets="interictal_vs_ictal"
    ).load()

    assert X_fn.shape == (12, 178)
    assert set(y_fn.tolist()) == {1, 2, 3}
    assert np.array_equal(X_fn, X_perm)
    assert np.array_equal(y_fn, y_perm)
    assert np.array_equal(g_fn, g_perm)
    assert np.array_equal(X_fn, X_named)
    assert np.array_equal(y_fn, y_named)
    assert np.array_equal(g_fn, g_named)

    # Unused folders (O, Z) need not exist when loading focal subset
    shutil.rmtree(tmp_path / "O")
    shutil.rmtree(tmp_path / "Z")
    X_sf, y_sf, _ = BonnEEGDataset(root=tmp_path, sets="focal_vs_ictal").load()
    X_sf2, y_sf2, _ = BonnEEGDataset(root=tmp_path, sets=["F", "S"]).load()
    assert X_sf.shape == (8, 178)
    assert set(y_sf.tolist()) == {1, 2}
    assert np.array_equal(X_sf, X_sf2)
    assert np.array_equal(y_sf, y_sf2)

    with pytest.raises(ValueError, match="non-empty"):
        BonnEEGDataset(root=tmp_path, sets=[])
    with pytest.raises(ValueError, match="Unknown Bonn EEG set"):
        BonnEEGDataset(root=tmp_path, sets=["S", "X"])
    with pytest.raises(ValueError, match="Unknown Bonn EEG subset"):
        BonnEEGDataset(root=tmp_path, sets="bogus_subset")


def test_eeg_complexity_features_shape_names_edge_cases_and_invariance():
    fe = EEGComplexityFeatures(fs=173.61, nperseg=128, n_subwindows=4)
    expected_names = [
        "hjorth_mobility",
        "hjorth_complexity",
        "spectral_entropy",
        "sef95",
        "petrosian_fd",
        "subwin_std_cv",
        "crest_factor",
    ]
    assert fe.feature_names == expected_names
    assert len(set(fe.feature_names)) == 7

    rng = np.random.default_rng(7)
    X_rand = rng.normal(size=(12, 178))
    out_rand = fe.transform(X_rand)
    assert out_rand.shape == (12, 7)
    assert np.isfinite(out_rand).all()

    # Scale and DC-offset invariance
    out_scaled = fe.transform(3.5 * X_rand + 12.0)
    assert np.allclose(out_rand, out_scaled, atol=1e-6)

    # Combined 28-feature stack matches feature_names length
    comb = CombinedFeatures([
        StatsFeatures(),
        BandPowerFeatures(fs=173.61, nperseg=128),
        fe,
    ])
    out_comb = comb.transform(X_rand)
    assert out_comb.shape == (12, 28)
    assert len(comb.feature_names) == 28
    assert len(set(comb.feature_names)) == 28

    # Edge cases: zero, constant, and short signals (n < nperseg)
    X_edge = np.vstack([
        np.zeros((2, 178)),
        np.full((2, 178), 7.5),
    ])
    out_edge = fe.transform(X_edge)
    assert out_edge.shape == (4, 7)
    assert np.isfinite(out_edge).all()
    for name in (
        "hjorth_mobility",
        "hjorth_complexity",
        "spectral_entropy",
        "sef95",
        "subwin_std_cv",
        "crest_factor",
    ):
        assert np.allclose(out_edge[:, expected_names.index(name)], 0.0)

    X_short = rng.normal(size=(5, 32))
    out_short = fe.transform(X_short)
    assert out_short.shape == (5, 7)
    assert np.isfinite(out_short).all()

    # Empty batch
    out_empty = fe.transform(np.empty((0, 178)))
    assert out_empty.shape == (0, 7)

    # Neurophysiological directionality: white noise vs clean 5 Hz sine; spike vs sine
    t = np.arange(178) / 173.61
    sine = np.sin(2.0 * np.pi * 5.0 * t)
    noise = rng.normal(size=178)
    spike = np.zeros(178)
    spike[89] = 10.0
    dir_feats = fe.transform(np.vstack([sine, noise, spike]))
    idx_ent = expected_names.index("spectral_entropy")
    idx_pfd = expected_names.index("petrosian_fd")
    idx_crest = expected_names.index("crest_factor")
    assert dir_feats[1, idx_ent] > dir_feats[0, idx_ent]
    assert dir_feats[1, idx_pfd] > dir_feats[0, idx_pfd]
    assert dir_feats[2, idx_crest] > dir_feats[0, idx_crest]

    # Validation errors
    with pytest.raises(ValueError, match="2D"):
        fe.transform(np.zeros(178))
    with pytest.raises(ValueError, match="Segment length"):
        fe.transform(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="fs"):
        EEGComplexityFeatures(fs=0)
    with pytest.raises(ValueError, match="nperseg"):
        EEGComplexityFeatures(nperseg=1)
    with pytest.raises(ValueError, match="n_subwindows"):
        EEGComplexityFeatures(n_subwindows=1)


def test_pipeline_runs_with_bonn_sets_and_eeg_complexity(tmp_path):
    data_root = tmp_path / "bonn_synth"
    _write_synthetic_bonn_tree(
        data_root, sets=("S", "F", "N"), n_recs=12, n_segs=3, seed=42
    )

    cfg = {
        "experiment": "test_eeg_interictal_pipeline",
        "dataset": {
            "name": "eeg_bonn",
            "params": {"root": str(data_root), "sets": ["S", "F", "N"]},
            "positive_labels": [1],
        },
        "features": [
            {"name": "stats"},
            {"name": "band_power", "params": {"fs": 173.61, "nperseg": 128}},
            {"name": "eeg_complexity", "params": {"fs": 173.61, "nperseg": 128}},
        ],
        "model": {"name": "logreg"},
        "cv": {"n_splits": 3, "seed": 42, "grouped": True},
        "output_dir": str(tmp_path / "outputs"),
    }
    folds, summary = pipeline.run_experiment(cfg, save=True)
    assert len(folds) == 3
    assert summary["roc_auc"] > 0.8
    payload = json.loads(
        (tmp_path / "outputs" / "test_eeg_interictal_pipeline" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["n_samples"] == 108
    assert payload["n_features"] == 28


def test_eval_eeg_interictal_helpers_and_plot_synthetic(tmp_path):
    script_path = ROOT / "scripts" / "eval_eeg_interictal.py"
    spec = importlib.util.spec_from_file_location("eval_eeg_interictal", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(12)
    t = np.arange(178) / 173.61
    X_parts, y_parts, g_parts = [], [], []
    for s in ("S", "F", "N", "O", "Z"):
        lbl = SET_TO_LABEL[s]
        for r in range(8):
            for seg in range(3):
                if s == "S":
                    sig = 75.0 * np.sin(2.0 * np.pi * 6.0 * t + r + seg) + rng.normal(
                        0.0, 5.0, size=178
                    )
                elif s == "F":
                    sig = 25.0 * np.sin(2.0 * np.pi * 12.0 * t + r) + rng.normal(
                        0.0, 12.0, size=178
                    )
                else:
                    sig = 10.0 * np.sin(2.0 * np.pi * 9.0 * t + r) + rng.normal(
                        0.0, 8.0, size=178
                    )
                X_parts.append(sig)
                y_parts.append(lbl)
                g_parts.append(f"{s}_rec_{r:02d}")

    X = np.asarray(X_parts, dtype=float)
    y = np.asarray(y_parts, dtype=int)
    groups = np.asarray(g_parts)

    X_fn, y_fn, _ = mod.filter_by_sets(X, y, groups, ["S", "F", "N"])
    assert X_fn.shape == (72, 178)
    assert set(y_fn.tolist()) == {1, 2, 3}

    summary = mod.evaluate_eeg_interictal(
        X,
        y,
        groups,
        n_splits=3,
        seed=42,
        include_cnn=False,
        n_repeats=2,
        top_n=8,
        include_importance=True,
    )
    assert set(summary["tasks"]) == {"all_5sets", "interictal_vs_ictal", "focal_vs_ictal"}
    for tinfo in summary["tasks"].values():
        assert tinfo["models"]["cnn1d"]["status"] == "skipped"
        for mkey in ("logreg_21", "rf_21", "hist_gb_21", "rf_28", "hist_gb_28"):
            assert tinfo["models"][mkey]["status"] == "ok"
            assert 0.0 <= tinfo["models"][mkey]["metrics"]["f1"] <= 1.0

    rates = summary["per_set_oof_rates"]
    assert set(rates["all_5sets_rf_21"]["by_set"]) == {"S", "F", "N", "O", "Z"}
    assert set(rates["interictal_rf_21"]["by_set"]) == {"S", "F", "N"}
    assert set(rates["interictal_rf_28"]["by_set"]) == {"S", "F", "N"}
    assert set(rates["focal_rf_21"]["by_set"]) == {"S", "F"}
    assert set(rates["focal_rf_28"]["by_set"]) == {"S", "F"}

    imp = summary["heldout_importance"]
    for ikey in ("interictal_rf_21", "interictal_rf_28"):
        rows = imp[ikey]["top_features"]
        assert len(rows) == 8
        means = [r["mean"] for r in rows]
        assert means == sorted(means, reverse=True)

    fig_path = tmp_path / "interictal_comparison.png"
    returned = mod.plot_interictal_analysis(summary, fig_path)
    assert returned == fig_path
    assert fig_path.exists()
    assert fig_path.stat().st_size > 5000


def test_stage_c_configs_are_valid_yaml():
    expected = [
        ("eeg_interictal_logreg.yaml", ("S", "F", "N"), False, 21),
        ("eeg_interictal_rf.yaml", ("S", "F", "N"), False, 21),
        ("eeg_interictal_rf_complexity.yaml", ("S", "F", "N"), False, 28),
        ("eeg_interictal_cnn.yaml", ("S", "F", "N"), True, 1),
        ("eeg_focal_rf.yaml", ("S", "F"), False, 21),
        ("eeg_focal_rf_complexity.yaml", ("S", "F"), False, 28),
        ("eeg_focal_cnn.yaml", ("S", "F"), True, 1),
    ]
    for fname, expected_sets, is_stateful, n_feats in expected:
        cfg = pipeline.load_config(ROOT / "configs" / fname)
        assert cfg["dataset"]["name"] == "eeg_bonn"
        assert cfg["cv"]["grouped"] is True
        ds = pipeline.build_dataset(cfg["dataset"])
        assert ds.sets == expected_sets
        fe = pipeline.make_feature_factory(cfg, ds)()
        assert fe.is_stateful is is_stateful
        if not is_stateful:
            assert len(fe.feature_names) == n_feats
