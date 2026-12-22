"""Verify the checkout without opening a physiological recording."""
import ast
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

from biomed.datasets.eeg_bonn import SET_TO_LABEL
from scripts import health_check

ROOT = Path(__file__).resolve().parents[1]


def test_health_check_never_loads_or_runs(monkeypatch, capsys):
    pipeline = health_check.pipeline

    def forbidden(*args, **kwargs):
        pytest.fail("A checkout check must not load data, train or evaluate")

    monkeypatch.setattr(pipeline, "run_experiment", forbidden)
    monkeypatch.setattr(pipeline, "load_experiment_data", forbidden)
    for dataset in pipeline.DATASETS.values():
        monkeypatch.setattr(dataset, "load", forbidden)
    health_check.main()
    count = len(list((ROOT / "configs").glob("*.yaml")))
    assert f"Validated {count} experiment" in capsys.readouterr().out


def test_empty_config_directory_is_not_a_pass(tmp_path):
    with pytest.raises(ValueError, match="No YAML"):
        health_check.check_configs(tmp_path)


def test_modeling_notebook_only_runs_original_tabular_baselines():
    """Adding a registry entry must never silently launch new notebook studies."""
    notebook = json.loads((ROOT / "notebooks/03_modeling.ipynb").read_bytes())
    source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    loop, = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.For)]
    assert ast.literal_eval(loop.iter) == ("logreg", "svm", "random_forest", "hist_gb")


def test_signals_only_does_not_run_evaluation(tmp_path, monkeypatch):
    from scripts import make_figures as figures

    synthetic = np.arange(5 * 178).reshape(5, 178)
    monkeypatch.setattr(figures.BonnEEGDataset, "load",
                        lambda self: (synthetic, np.arange(1, 6), np.arange(5)))
    monkeypatch.setattr(figures, "plot_evaluation", lambda *args: pytest.fail("unexpected fit"))
    monkeypatch.setattr(sys, "argv", ["make_figures", "--signals-only", "--output-dir", str(tmp_path)])
    figures.main()
    assert list(tmp_path.iterdir()) == [tmp_path / "signals.png"]


@pytest.mark.parametrize("name", ["01_data_exploration", "02_feature_exploration", "04_evaluation"])
def test_bonn_display_labels_and_saved_counts(name):
    notebook = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_bytes())
    cell, = [c for c in notebook["cells"] if "labels = {" in "".join(c["source"])]
    labels = ast.literal_eval(ast.parse("".join(cell["source"])).body[0].value)
    assert labels[SET_TO_LABEL["F"]] == "Seizure focus (F)"
    assert labels[SET_TO_LABEL["N"]] == "Contralateral hippocampus (N)"
    output, = cell["outputs"]
    if name != "04_evaluation":
        assert output["data"]["image/png"]
        return
    table = "".join(output["data"]["text/html"])
    report = json.loads((ROOT / "docs/eeg_interictal_summary.json").read_bytes())
    for record in report["per_set_oof_rates"]["all_5sets_rf_21"]["by_set"].values():
        label = labels[record["label"]]
        row, = [row for row in table.split("</tr>") if f"<th>{label}</th>" in row]
        count, rate, size = re.findall(r"<td>(.*?)</td>", row)
        assert int(count) == record["n_pred_seizure"]
        assert int(size) == record["n_total"]
        assert float(rate) == pytest.approx(int(count) / int(size), abs=0.00005)
