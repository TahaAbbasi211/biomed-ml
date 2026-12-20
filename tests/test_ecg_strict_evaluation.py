import json
from pathlib import Path

import numpy as np
import pytest

from biomed import pipeline
from biomed.datasets.mitbih import DEFAULT_ROOT, MITBIHDataset
from biomed.evaluation.metrics import ecg_metrics
from biomed.evaluation.mitbih import CONVENTIONAL, STRICT, resolve_split
from scripts.eval_ecg_strict import compare
from tests.test_mitbih_protocols import cohort, evaluation


def test_report_includes_unpredicted_f():
    scores = ecg_metrics([0, 1, 2, 3], [0, 1, 2, 0])
    assert scores["class_order"] == list("NSVF")
    assert scores["per_class"]["F"] == dict.fromkeys(["precision", "recall", "f1"], 0.)
    assert scores["confusion_matrix"][3] == [1, 0, 0, 0]
    assert scores["macro_f1_nsvf"] == pytest.approx(scores["macro_f1_nsv"] * .75)
    assert scores["balanced_accuracy"] == .75


def test_paired_replay_and_strict_pipeline(monkeypatch, tmp_path):
    data = cohort()
    monkeypatch.setattr(MITBIHDataset, "load_with_metadata", lambda self: data)
    cfg = {"experiment": "a", "task": "multiclass", "dataset": {"name": "mitbih"},
           "model": {"name": "logreg"}, "features": [{"name": "raw"}],
           "evaluation": evaluation(False), "output_dir": str(tmp_path)}
    strict = {**cfg, "experiment": "b", "evaluation": evaluation()}
    with pytest.warns(UserWarning, match="201"):
        report = compare(cfg, strict, MITBIHDataset())
    assert report["verification"]["prediction_mismatches"] == 0
    assert report["verification"]["shared_samples"] == 84
    folds, _ = pipeline.run_experiment(strict)
    output = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert output["n_samples"] == 172
    assert output["split_audit"] == report["protocols"][STRICT]["split_audit"]
    assert folds.loc[0, "accuracy"] == report["protocols"][STRICT]["metrics"]["accuracy"]


def test_real_mitbih_population_if_available():
    if not any(DEFAULT_ROOT.glob("*.hea")):
        pytest.skip("Local MIT-BIH WFDB data unavailable. No download performed.")
    pytest.importorskip("wfdb")
    ds = MITBIHDataset(use_cache=False)
    X, y, m = ds.load_with_metadata()
    with pytest.warns(UserWarning, match="201"):
        a = resolve_split(ds, evaluation(False), m, X, y, m.record_ids)
    b = resolve_split(ds, evaluation(), m, X, y, m.record_ids)
    assert np.array_equal(a.train, b.train) and a.train.sum() == 50969
    assert a.test.sum() == 49661 and b.test.sum() == 47527
    assert np.bincount(y[a.test]).tolist() == [44218, 1836, 3219, 388]
    assert np.bincount(y[b.test]).tolist() == [42159, 1781, 3200, 387]
    assert np.bincount(y[m.record_ids == "202"]).tolist() == [2059, 55, 19, 1]
    assert a.audit["n_records"] == 44 and b.audit["n_records"] == 43
    assert a.audit["n_subjects"] == b.audit["n_subjects"] == 43


@pytest.mark.parametrize("protocol,expected", [
    (CONVENTIONAL, [.937013, .703106, .655072, .187879, .168845, .510972]),
    (STRICT, [.937488, .698738, .657717, .173519, .150477, .534653]),
])
def test_published_histgb_against_part_zero(protocol, expected):
    path = Path(__file__).resolve().parents[1] / "docs" / "ecg_strict_summary.json"
    result = json.loads(path.read_text())["models"]["hist_gb"]["protocols"][protocol]
    metrics = result["metrics"]
    per_class = metrics["per_class"]
    actual = [metrics["accuracy"], metrics["macro_f1_nsv"], metrics["macro_f1_nsvf"],
              per_class["S"]["f1"], per_class["S"]["recall"], per_class["F"]["f1"]]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-7)
    cm = np.asarray(metrics["confusion_matrix"])
    assert cm.sum(axis=1).tolist() == list(result["split_audit"]["test"]["class_counts"].values())
    assert metrics["accuracy"] == pytest.approx(np.trace(cm) / cm.sum())
