"""Negative controls from the Part 1C review, with synthetic rows only."""
from copy import deepcopy
import json

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from biomed.evaluation import ecg_holdout as protocol
from biomed.evaluation.prediction_archive import (
    archive_hashes, save_predictions, verified_predictions, write_manifest,
)
from scripts import eval_ecg_locked as run
from scripts.eval_ecg_ds1_paired import analyse, verify_protocol
from tests.test_ecg_locked import fixture


def archive(tmp_path):
    rows, _, y, _, _ = fixture()
    rows["proba_raw"][0] = [.1, .7, .1, .1]
    rows["pred_raw"] = rows["proba_raw"].argmax(1)
    path = tmp_path / "run"
    path.mkdir()
    file = path / "hist_gb.npz"
    summary = {"subset": "DS1", "n": len(y)}
    sha = save_predictions(file, rows)
    pin = write_manifest(path, summary, {file.name: sha})
    return file, rows, summary, pin


def test_within_fold_same_class_patient_swap_fails(tmp_path):
    file, rows, summary, pin = archive(tmp_path)
    hashes = archive_hashes(file.parent, summary, pin)
    i, j = 0, 20
    assert rows["outer_fold"][i] == rows["outer_fold"][j]
    assert rows["targets"][i] == rows["targets"][j]
    assert rows["subject_ids"][i] != rows["subject_ids"][j]
    assert rows["pred_raw"][i] != rows["pred_raw"][j]
    before = np.bincount(4 * rows["targets"] + rows["pred_raw"])
    with verified_predictions(file, hashes) as snapshot:
        for key in ("proba_raw", "pred_raw"):
            rows[key][[i, j]] = rows[key][[j, i]]
        np.savez_compressed(file, **rows)
        # A concurrent replacement must never change the bytes in an open snapshot.
        assert snapshot["pred_raw"][i] == 1
    np.testing.assert_array_equal(np.bincount(4 * rows["targets"] + rows["pred_raw"]), before)
    with pytest.raises(ValueError, match="Unverified"):
        with verified_predictions(file, hashes):
            pytest.fail("Changed archive passed")


@pytest.mark.parametrize("field", ["subject_ids", "record_ids", "sample_ids", "targets", "outer_fold"])
def test_manifest_covers_identity_and_membership(tmp_path, field):
    file, rows, summary, pin = archive(tmp_path)
    rows[field] = np.roll(rows[field], 1)
    np.savez_compressed(file, **rows)
    with pytest.raises(ValueError, match="Unverified"):
        with verified_predictions(file, archive_hashes(file.parent, summary, pin)):
            pytest.fail("Modified metadata passed")


def test_no_automatic_trust_or_overwrite(tmp_path):
    file, rows, summary, pin = archive(tmp_path)
    with pytest.raises(FileExistsError):
        save_predictions(file, rows)
    with pytest.raises(ValueError, match="Unverified"):
        with verified_predictions(file, archive_hashes(file.parent, summary)):
            pytest.fail("New data silently approved as historical")
    with pytest.raises(ValueError, match="summary mismatch"):
        archive_hashes(file.parent, dict(summary, n=0), pin)
    manifest = tmp_path / "manifests/run.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        archive_hashes(file.parent, summary, pin)


@pytest.mark.parametrize("consumer", ["paired", "holdout"])
def test_untrusted_file_rejected_by_both_consumers(tmp_path, consumer, monkeypatch):
    source = json.loads(run.ARCHIVE.read_text(encoding="utf-8"))
    run.write_json(tmp_path / "summary.json", source)
    for key in protocol.BASES:
        save_predictions(tmp_path / f"{key}.npz", fixture()[0])
    monkeypatch.setattr(run, "ds1_matrix", lambda *args: pytest.fail("Reached the training data"))
    with pytest.raises(ValueError, match="Unverified prediction archive"):
        if consumer == "paired":
            analyse(tmp_path)
        else:
            run.train(tmp_path, tmp_path)


@pytest.mark.parametrize("rule", list(protocol.RULE_SOURCE))
def test_probability_source_alias_rejected(rule):
    reference = json.loads(run.ARCHIVE.read_text(encoding="utf-8"))
    altered = deepcopy(reference)
    altered["models"]["hist_gb"]["methods"][rule]["probability_source"] = "alias"
    with pytest.raises(ValueError, match="probability source"):
        verify_protocol(altered, reference)


def test_factory_checks_scaler_before_fit(monkeypatch):
    source = json.loads(run.ARCHIVE.read_text(encoding="utf-8"))
    model, _ = run.make_candidate("logreg", source)
    model[0].set_params(with_mean=False)
    monkeypatch.setattr(run.pipeline, "make_model_factory", lambda cfg: lambda: model)
    with pytest.raises(ValueError, match="preprocessing"):
        run.make_candidate("logreg", source)


@pytest.fixture(scope="module")
def trained():
    rows, meta, y, _, _ = fixture()
    policy = protocol.fit_ds1_policy(rows, meta, y)
    source = json.loads(run.ARCHIVE.read_text(encoding="utf-8"))
    X = np.random.default_rng(42).normal(size=(len(y), 3))
    fitted = {}
    for key in run.ESTIMATORS:
        model, _ = run.make_candidate(key, source)
        model.fit(X, y)
        fitted[key] = (model, *deepcopy(policy)) if key in protocol.BASES else (model, {}, {})
    return fitted, meta, y


@pytest.mark.parametrize("change", ["scaler", "coefficients", "substitution", "temperature",
                                    "sigmoid", "weight", "contrast", "source", "labels", "missing"])
def test_live_drift_rejected_before_ds2(trained, tmp_path, monkeypatch, change):
    fitted, meta, y = deepcopy(trained)
    lock = run.json_metadata(dict(
        plan_sha256=run.digest(run.PLAN), archive_sha256=run.digest(run.ARCHIVE),
        contrasts=protocol.CONTRASTS, rules=protocol.RULE_SOURCE,
        training_rows_sha256=run.training_digest(meta, y),
        models={k: dict(**run.fitted_spec(k, v), fit_seconds=0) for k, v in fitted.items()}))
    run.write_json(tmp_path / "lock.json", lock)
    run.verify_lock(tmp_path, fitted, meta, y, lock)
    model, maps, weights = fitted["logreg"]
    if change == "scaler":
        model[0].mean_[0] += 1
    elif change == "coefficients":
        model[-1].coef_[0, 0] += 1
    elif change == "substitution":
        fitted["rf"] = DummyClassifier(), maps, weights
    elif change == "temperature":
        maps["temperature"].temperature_ *= 2
    elif change == "sigmoid":
        maps["sigmoid"].calibrators_[0].intercept_[0] += 1
    elif change == "weight":
        weights["sigmoid_f1"][3] = 0.
    elif change == "contrast":
        monkeypatch.delitem(protocol.CONTRASTS, "rf_joint_minus_raw")
    elif change == "source":
        monkeypatch.setitem(protocol.RULE_SOURCE, "raw", "temperature")
    elif change == "labels":
        y[0] = 1
    else:
        del fitted["rf"]
    monkeypatch.setattr(run, "MITBIHDataset", lambda **kw: pytest.fail("DS2 accessed"))
    with pytest.raises(ValueError, match="changed|Unexpected"):
        run.evaluate(tmp_path, fitted, meta, y, lock)


@pytest.mark.parametrize("change", ["integer", "float", "empty", "short", "matrix",
                                    "targets", "groups", "probability", "decision"])
def test_invalid_cohort_fails_before_indexing(change):
    y = np.arange(8) % 4
    g = np.arange(8)
    mask = g < 4
    probs = {f"{m}/{s}": np.full((8, 4), .25)
             for m in protocol.BASES for s in protocol.RULE_SOURCE.values()}
    preds = {f"{m}/{k}": y for m in protocol.BASES for k in protocol.RULE_SOURCE}
    preds["hist_gb_75/raw"] = y
    probs["hist_gb_75/raw"] = probs["rf/raw"]
    if change == "integer":
        mask = mask.astype(int)
    elif change == "float":
        mask = mask.astype(float)
    elif change == "empty":
        mask[:] = False
    elif change == "short":
        mask = mask[:-1]
    elif change == "matrix":
        mask = mask[:, None]
    elif change == "targets":
        y = y[:, None]
    elif change == "groups":
        g = g[:-1]
    elif change == "probability":
        probs["rf/raw"] = probs["rf/raw"][:-1]
    else:
        preds["hist_gb/raw"] = y[:-1]
    with pytest.raises(ValueError):
        protocol.score_cohort(y, g, mask, probs, preds, draws=5)
