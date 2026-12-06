import json

import pandas as pd
import pytest

from biomed import compare


def _write_summary(root, folder, payload):
    path = root / folder / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_summaries_filters_non_experiment_files(tmp_path):
    _write_summary(tmp_path, "exp_bin", {
        "experiment": "exp_bin",
        "dataset": "eeg_bonn",
        "task": "binary",
        "evaluation": "cv",
        "model": "random_forest",
        "n_samples": 11500,
        "n_features": 21,
        "summary": {
            "accuracy": 0.9748,
            "accuracy_std": 0.0192,
            "f1": 0.9376,
            "f1_std": 0.0475,
            "roc_auc": 0.9951,
            "roc_auc_std": 0.0060,
        },
    })
    _write_summary(tmp_path, "exp_mc", {
        "experiment": "exp_mc",
        "dataset": "mitbih",
        "task": "multiclass",
        "evaluation": "holdout",
        "model": "ecg_rf",
        "n_samples": 100630,
        "n_features": 57,
        "summary": {
            "accuracy": 0.9275,
            "macro_precision": 0.6725,
            "macro_recall": 0.6924,
            "macro_f1": 0.6818,
        },
    })
    # Non-experiment JSON schema (like eeg_gamma_ablation/summary.json)
    _write_summary(tmp_path, "ablation", {"seed": 42, "results": [{"f1": 0.9}]})
    # Malformed JSON
    bad = tmp_path / "broken" / "summary.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{not valid json", encoding="utf-8")

    records = compare.load_summaries(tmp_path)
    assert [r["experiment"] for r in records] == ["exp_bin", "exp_mc"]
    assert records[0]["f1"] == pytest.approx(0.9376)
    assert records[1]["macro_f1"] == pytest.approx(0.6818)


def test_build_comparison_table_filter_sort_and_formatting():
    records = [
        {
            "experiment": "b_bin",
            "dataset": "eeg_bonn",
            "task": "binary",
            "evaluation": "cv",
            "model": "logreg",
            "n_samples": 100,
            "n_features": 21,
            "accuracy": 0.90,
            "f1": 0.85,
            "f1_std": 0.02,
            "roc_auc": 0.92,
        },
        {
            "experiment": "a_bin",
            "dataset": "eeg_bonn",
            "task": "binary",
            "evaluation": "cv",
            "model": "random_forest",
            "n_samples": 100,
            "n_features": 21,
            "accuracy": 0.95,
            "f1": 0.91,
            "f1_std": 0.01,
            "roc_auc": 0.98,
        },
        {
            "experiment": "c_mc",
            "dataset": "mitbih",
            "task": "multiclass",
            "evaluation": "holdout",
            "model": "ecg_rf",
            "n_samples": 200,
            "n_features": None,
            "accuracy": 0.88,
            "macro_f1": 0.67,
        },
    ]

    df_bin = compare.build_comparison_table(
        records, task="binary", sort_by="f1", format_std=True
    )
    assert list(df_bin["experiment"]) == ["a_bin", "b_bin"]
    assert df_bin.loc[0, "f1"] == "0.9100 ± 0.0100"
    assert df_bin.loc[0, "roc_auc"] == "0.9800"
    assert df_bin.loc[0, "precision"] == "-"

    df_num = compare.build_comparison_table(
        records, task="binary", metrics=["f1", "roc_auc"],
        sort_by="roc_auc", format_std=False,
    )
    assert list(df_num["experiment"]) == ["a_bin", "b_bin"]
    assert df_num["f1"].iloc[0] == pytest.approx(0.91)
    assert df_num["f1_std"].iloc[0] == pytest.approx(0.01)
    assert "roc_auc_std" not in df_num.columns

    df_mixed = compare.build_comparison_table(
        records, sort_by="f1", format_std=True
    )
    assert list(df_mixed["experiment"]) == ["a_bin", "b_bin", "c_mc"]

    md = compare.format_markdown(df_mixed)
    assert "| experiment" in md
    assert "0.9100 ± 0.0100" in md
    assert compare.format_markdown(pd.DataFrame()) == "No experiment summaries found."


def test_compare_cli_markdown_and_csv_save(tmp_path, capsys):
    _write_summary(tmp_path, "exp1", {
        "experiment": "exp1",
        "dataset": "heart_cleveland",
        "task": "binary",
        "evaluation": "cv",
        "model": "random_forest",
        "n_samples": 303,
        "n_features": 13,
        "summary": {"accuracy": 0.8449, "f1": 0.8292, "roc_auc": 0.9134},
    })

    rc = compare.main(["--output-dir", str(tmp_path), "--task", "binary"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "| exp1" in out
    assert "0.9134" in out

    csv_out = tmp_path / "reports" / "leaderboard.csv"
    rc_csv = compare.main([
        "--output-dir", str(tmp_path),
        "--format", "csv",
        "--save", str(csv_out),
    ])
    assert rc_csv == 0
    assert csv_out.exists()
    loaded = pd.read_csv(csv_out)
    assert list(loaded["experiment"]) == ["exp1"]
    assert loaded.loc[0, "roc_auc"] == pytest.approx(0.9134)
