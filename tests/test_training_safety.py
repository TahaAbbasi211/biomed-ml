from contextlib import nullcontext

import numpy as np
import pytest

from biomed import pipeline, train
from biomed.datasets.mitbih import DS1, DS2_STRICT, MITBIHDataset, subject_ids_for
from biomed.evaluation.mitbih import CONVENTIONAL, STRICT
from tests.test_mitbih_protocols import cohort, evaluation


@pytest.mark.parametrize("protocol", [CONVENTIONAL, STRICT, "ds1_only"])
def test_export_fit_scope_and_provenance(monkeypatch, protocol):
    X, y, m = cohort()
    tr = np.isin(m.record_ids, DS1)
    X[~tr] += 1e6

    def load(ds):
        if ds.subset == "DS1":
            return X[tr], y[tr], m[tr]
        return X, y, m

    class Probe:
        def fit_transform(self, data, target, groups):
            np.testing.assert_array_equal(groups, m.record_ids[tr])
            np.testing.assert_array_equal(target, y[tr])
            np.testing.assert_array_equal(data, X[tr])
            return data

    monkeypatch.setattr(MITBIHDataset, "load_with_metadata", load)
    monkeypatch.setitem(pipeline.FEATURES, "probe", Probe)
    cfg = {"experiment": "demo", "dataset": {"name": "mitbih"}, "task": "multiclass",
           "features": [{"name": "probe"}], "model": {"name": "logreg"}}
    if protocol == "ds1_only":
        cfg["dataset"]["params"] = {"subset": "DS1"}
    else:
        cfg["evaluation"] = evaluation(protocol == STRICT)
    with pytest.warns(UserWarning, match="201") if protocol == CONVENTIONAL else nullcontext():
        bundle = train.train_final_model(cfg)
    scaler = bundle["model"].steps[0][1]
    np.testing.assert_array_equal(scaler.mean_, X[tr].mean(axis=0))
    p = bundle["provenance"]
    assert p["protocol"] == protocol and p["config_sha256"] == train.config_digest(cfg)
    assert p["training_record_ids"] == DS1 and p["n_training_samples"] == tr.sum()
    assert p["training_subject_ids"] == sorted(subject_ids_for(DS1))
    assert p["independent_holdout"] == (protocol != CONVENTIONAL)
    assert p["reserved_strict_records"] == DS2_STRICT
    assert len(p["training_sample_sha256"]) == 64


def test_reject_ambiguous_mitbih_export():
    with pytest.raises(ValueError, match="DS1"):
        train.train_final_model({"dataset": {"name": "mitbih"}})


def test_refuse_overwrite_before_fit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    path = tmp_path / "models" / "existing.joblib"
    path.write_bytes(b"old")
    monkeypatch.setattr(train, "load_config", lambda _: {"experiment": "existing"})
    with pytest.raises(FileExistsError):
        train.main(["demo.yaml"])
    assert path.read_bytes() == b"old"
