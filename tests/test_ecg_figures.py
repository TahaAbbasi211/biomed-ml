import importlib.util
from pathlib import Path

import numpy as np


def _load_ecg_figures_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_ecg_figures.py"
    spec = importlib.util.spec_from_file_location("make_ecg_figures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plot_example_beats_writes_png(tmp_path):
    mod = _load_ecg_figures_module()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 202))
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    out = tmp_path / "ecg_beats.png"
    mod.plot_example_beats(X, y, out)
    assert out.exists() and out.stat().st_size > 1000


def test_plot_ecg_confusion_matrices_writes_png(tmp_path):
    mod = _load_ecg_figures_module()
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 4, size=40)
    preds = {
        "HistGB": y_true.copy(),
        "Hybrid CNN": rng.integers(0, 4, size=40),
    }
    out = tmp_path / "ecg_cm.png"
    mod.plot_ecg_confusion_matrices(y_true, preds, out)
    assert out.exists() and out.stat().st_size > 1000


def test_plot_ecg_model_comparison_writes_png(tmp_path):
    mod = _load_ecg_figures_module()
    ds1_rows = [
        {
            "label": "RF (base)",
            "macro_f1": 0.65, "macro_f1_std": 0.15,
            "f1_0": 0.94, "f1_0_std": 0.04,
            "f1_1": 0.31, "f1_1_std": 0.35,
            "f1_2": 0.69, "f1_2_std": 0.18,
        },
        {
            "label": "HistGB (rich)",
            "macro_f1": 0.76, "macro_f1_std": 0.12,
            "f1_0": 0.97, "f1_0_std": 0.02,
            "f1_1": 0.43, "f1_1_std": 0.34,
            "f1_2": 0.87, "f1_2_std": 0.08,
        },
    ]
    ds2_rows = [
        {"label": "RF (base)", "macro_f1": 0.68, "f1_0": 0.96, "f1_1": 0.17, "f1_2": 0.91},
        {"label": "Hybrid CNN", "macro_f1": 0.72, "f1_0": 0.97, "f1_1": 0.25, "f1_2": 0.94},
    ]
    out = tmp_path / "ecg_cmp.png"
    mod.plot_ecg_model_comparison(ds1_rows, ds2_rows, out)
    assert out.exists() and out.stat().st_size > 1000
