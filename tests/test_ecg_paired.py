"""Subject-level reference calculations and DS1 archive safeguards."""
import json

import numpy as np
import pytest
from sklearn.metrics import f1_score

from biomed.evaluation.ecg_paired import paired_ecg_summary
from scripts.eval_ecg_ds1_paired import ARCHIVE, verify_protocol


Y = np.array([0, 0, 0, 1, 2, 3])
G = np.array(["a", "a", "a", "b", "b", "c"])
PREDS = {"a": np.array([0, 0, 0, 0, 2, 0]), "b": np.array([0, 1, 0, 1, 2, 3])}
PAIR = {"delta": ("a", "b")}


def test_cluster_multiplicity_and_pairing_against_explicit_rows():
    report, local = paired_ecg_summary(Y, G, PREDS, PAIR, draws=100)
    assert "subject_ids" not in json.dumps(report, allow_nan=False)
    assert local["subject_ids"] == ["a", "b", "c"]
    accuracy = report["rules"]["a"]
    assert accuracy["accuracy"]["estimate"] == pytest.approx(4/6)
    assert accuracy["patient_mean_accuracy"]["estimate"] == pytest.approx((1 + .5 + 0)/3)
    rng = np.random.Generator(np.random.PCG64(42))
    counts = rng.multinomial(3, [1/3]*3, 100)
    assert report["support"]["F"] == dict(beats=1, subjects=1, absent_draws=sum(counts[:, 2] == 0))
    deltas = []
    for row in counts:
        idx = np.repeat(np.arange(len(Y)), row[[0, 0, 0, 1, 1, 2]])
        a, b = [f1_score(Y[idx], p[idx], labels=[0, 1, 2, 3], average="macro",
                         zero_division=0) for p in PREDS.values()]
        deltas.append(a - b)
    scores = report["differences"]["delta"]["metrics"]["macro_f1_nsvf"]
    np.testing.assert_allclose([scores["ci_low"], scores["ci_high"]],
                               np.percentile(deltas, [2.5, 97.5]))
    assert scores["se"] == pytest.approx(np.std(deltas, ddof=1))
    assert scores["n_valid"] == 100


def test_reversal_ties_multiplicity_and_determinism():
    predictions = dict(PREDS, copy=PREDS["a"])
    pairs = dict(PAIR, reverse=("b", "a"), same=("a", "copy"))
    report, _ = paired_ecg_summary(Y, G, predictions, pairs, draws=100)
    assert report == paired_ecg_summary(Y, G, predictions, pairs, draws=100)[0]
    first, reverse, same = [value["metrics"] for value in report["differences"].values()]
    for key, result in first.items():
        assert result["level"] == pytest.approx(1 - .05/3 if key == "macro_f1_nsvf" else .95)
        assert result["estimate"] == -reverse[key]["estimate"]
        assert result["ci_low"] == pytest.approx(-reverse[key]["ci_high"])
        assert same[key]["ci_low"] == same[key]["ci_high"] == 0


@pytest.mark.parametrize("args", [
    (Y, G[:-1], PREDS, PAIR), (Y, ["a"]*6, PREDS, PAIR),
    (Y, G, dict(PREDS, a=[1, 2]), PAIR), (Y + 1, G, PREDS, PAIR),
    (Y, G, PREDS, {"wrong": ("a", "missing")}),
])
def test_invalid_inputs(args):
    with pytest.raises(ValueError):
        paired_ecg_summary(*args, draws=20)


@pytest.mark.parametrize("change", ["holdout", "iterations", "policy", "confusion", "missing",
                                    "weights", "fold"])
def test_archive_rejects_other_experiments(change):
    source = ARCHIVE.read_text(encoding="utf-8")
    report, published = json.loads(source), json.loads(source)
    verify_protocol(report, published)
    model = report["models"]["hist_gb"]
    if change == "holdout":
        report["subset"] = "DS2_STRICT"
    elif change == "iterations":
        model["config"]["params"]["max_iter"] = 75
    elif change == "policy":
        report["weight_policy"]["F"] = [0]
    elif change == "confusion":
        model["methods"]["raw"]["pooled"]["confusion_matrix"][0][0] += 1
    elif change == "weights":
        model["folds"][0]["weights"] = {}
    elif change == "fold":
        model["folds"][1]["metrics"]["raw"]["confusion_matrix"][0][0] += 1
    else:
        del model["methods"]["raw"]
    with pytest.raises(ValueError):
        verify_protocol(report, published)
