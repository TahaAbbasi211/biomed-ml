"""Synthetic controls for the Part 1C frozen comparison."""
import json

import numpy as np
import pytest

from biomed.datasets.mitbih import DS1
from biomed.evaluation.ecg_holdout import (BASES, SELECTED, apply_policy, fit_ds1_policy,
                                           holdout_masks, score_cohort)
from biomed.evaluation.mitbih import CONVENTIONAL, STRICT
from scripts import eval_ecg_locked as run
from tests.test_mitbih_protocols import cohort


def fixture():
    _, y, meta = cohort()
    mask = np.isin(meta.record_ids, DS1)
    tr, va = meta[mask], meta[~mask]
    archive = dict(sample_ids=tr.sample_ids, subject_ids=tr.subject_ids,
                   record_ids=tr.record_ids, targets=y[mask],
                   outer_fold=np.repeat(np.arange(22) % 5, 4),
                   proba_raw=.8 * np.eye(4)[y[mask]] + .05)
    return archive, tr, y[mask], va, y[~mask]


@pytest.mark.parametrize("field", ["sample_ids", "record_ids", "subject_ids", "targets", "outer_fold"])
def test_misaligned_archive_or_leaking_fold(field):
    a, tr, y, _, _ = fixture()
    a[field] = np.roll(a[field], 1)
    with pytest.raises(ValueError, match="alignment|assignment"):
        fit_ds1_policy(a, tr, y)


def test_holdout_rejected_for_policy_training():
    a, _, _, va, y = fixture()
    with pytest.raises(ValueError, match="DS1 subjects only"):
        fit_ds1_policy(a, va, y)


@pytest.mark.parametrize("key", [*BASES, SELECTED])
def test_estimator_lock(key):
    published = json.loads(run.ARCHIVE.read_text(encoding="utf-8"))
    _, estimator = run.make_candidate(key, published)
    if key in ("hist_gb", SELECTED):
        assert estimator.early_stopping is False
        assert estimator.max_iter == (75 if key == SELECTED else 25)
    elif key == "rf":
        assert estimator.n_estimators == 50 and estimator.n_jobs == 1
    else:
        assert estimator.tol == 1e-4


def test_lock_change_rejected_before_data_access(tmp_path):
    (tmp_path / "lock.json").write_text('{"seed": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="protocol changed"):
        run.evaluate(tmp_path, {}, None, None, {"seed": 42})


def test_strict_mask_uses_identical_rows_even_if_test_order_changes():
    _, tr, y, va, test_y = fixture()
    order = np.random.default_rng(42).permutation(len(va))
    with pytest.warns(UserWarning, match="201 and 202"):
        masks, audits = holdout_masks(tr, y, va[order], test_y[order])
    assert masks[CONVENTIONAL].all()
    np.testing.assert_array_equal(masks[STRICT], va.record_ids[order] != "202")
    assert audits[STRICT]["patient_disjoint"]
    assert not audits[CONVENTIONAL]["patient_disjoint"]


def test_joint_decisions_do_not_change_probability_metrics_or_use_test_labels():
    data, tr, y, va, test_y = fixture()
    maps, weights = fit_ds1_policy(data, tr, y)
    raw = np.random.default_rng(17).dirichlet(np.ones(4), len(va))
    p, pred = apply_policy(raw, maps, weights)
    assert not (pred["sigmoid_f0_historical"] == 3).any()
    all_p = {f"{m}/{k}": v for m in BASES for k, v in p.items()}
    all_pred = {f"{m}/{k}": v for m in BASES for k, v in pred.items()}
    all_p[f"{SELECTED}/raw"] = raw
    all_pred[f"{SELECTED}/raw"] = pred["raw"]
    strict = va.record_ids != "202"
    args = (va.subject_ids, strict, all_p, all_pred)
    result, private = score_cohort(test_y, *args, draws=64)
    assert len(private["subject_ids"]) == 21
    assert "subject_ids" not in json.dumps(result, allow_nan=False)
    assert len(result["metrics"]) == 16
    diffs = result["bootstrap"]["differences"]
    assert len(diffs) == 6
    for row in diffs.values():
        assert row["metrics"]["macro_f1_nsvf"]["level"] == pytest.approx(1 - .05/6)
    for m in BASES:
        for field in ("brier", "ece", "log_loss", "ap_s"):
            assert len({result["metrics"][m+"/"+k][field] for k in pred if k.startswith("sigmoid")}) == 1
    test_y[~strict] = 0
    assert score_cohort(test_y, *args, draws=64)[0] == result
    again = apply_policy(raw, maps, weights)[1]
    for key in pred:
        np.testing.assert_array_equal(pred[key], again[key])
    del all_pred[f"{SELECTED}/raw"]
    with pytest.raises(ValueError, match="complete locked"):
        score_cohort(test_y, *args, draws=64)
