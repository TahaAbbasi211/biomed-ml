from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from biomed import pipeline
from biomed.data import SampleMetadata
from biomed.datasets.mitbih import (DS1, DS2, DS2_STRICT, MITBIHDataset, beat_ids,
                                    subject_ids_for)
from biomed.evaluation.mitbih import (CONVENTIONAL, STRICT, partition_overlap,
                                       protocol_records, resolve_split,
                                       validate_patient_disjoint)


def cohort():
    records = np.repeat(sorted(DS1 + DS2), 4)
    pos = np.tile([300, 600, 900, 1200], 44)
    meta = SampleMetadata(subject_ids_for(records), records, beat_ids(records, pos), pos)
    y = np.tile(np.arange(4), 44)
    return np.arange(len(y) * 2).reshape(-1, 2).astype(float), y, meta


def evaluation(strict=True):
    ev = {"type": "holdout", "train_groups": "DS1", "test_groups": "DS2"}
    if strict:
        ev.update(protocol=STRICT, test_groups="DS2_STRICT")
    return ev


def test_protocols_and_audit():
    X, y, m = cohort()
    ds = MITBIHDataset()
    with pytest.warns(UserWarning, match="201 and 202"):
        a = resolve_split(ds, evaluation(False), m, X, y, m.record_ids)
    b = resolve_split(ds, evaluation(), m, X, y, m.record_ids)
    assert a.audit["protocol"] == CONVENTIONAL and not a.audit["patient_disjoint"]
    assert a.audit["n_subjects"] == b.audit["n_subjects"] == 43
    assert a.audit["subject_overlap"] == ["mitbih_201_202"]
    assert a.audit["affected_record_ids"] == ["201", "202"]
    assert a.audit["record_overlap"] == []
    assert b.audit["patient_disjoint"] and not b.audit["subject_overlap"]
    assert a.audit["n_unseen_test_subjects"] == b.audit["n_unseen_test_subjects"] == 21
    assert b.audit["test"]["record_ids"] == DS2_STRICT == [r for r in DS2 if r != "202"]
    assert b.audit["test"]["n_samples"] == 84
    assert b.audit["test"]["class_counts"] == dict.fromkeys("NSVF", 21)
    assert np.array_equal(a.train, b.train)
    assert set(m.record_ids[a.test & ~b.test]) == {"202"}
    assert partition_overlap(["201"], ["201"])["record_overlap"] == ["201"]
    with pytest.raises(ValueError, match="201.*202"):
        validate_patient_disjoint(["201"], ["202"])


@pytest.mark.parametrize("changes,pattern", [
    ({"protocol": "bad"}, "protocol"),
    ({"protocol": ["strict"]}, "protocol"),
    ({"test_groups": "DS2"}, "201.*202"),
    ({"test_groups": ["201"]}, "overlap.*201"),
    ({"test_groups": ["999"]}, "999"),
    ({"train_groups": []}, "Empty"),
    ({"test_groups": []}, "Empty"),
    ({"test_size": .2}, "test_size"),
    ({"test_groups": DS2_STRICT[:-1]}, "requires"),
    ({"type": "cv"}, "protocol"),
])
def test_bad_partition_rejected_before_fit(changes, pattern):
    X, y, m = cohort()
    cfg = {"evaluation": {**evaluation(), **changes}}
    with pytest.raises(ValueError, match=pattern):
        pipeline.run_evaluation(cfg, lambda: pytest.fail("model built"), X, y, m.record_ids,
                                MITBIHDataset(), metadata=m)


def test_missing_records_and_metadata_corruption():
    X, y, m = cohort()
    ds = MITBIHDataset()
    records = m.record_ids
    with pytest.raises(ValueError, match="dataset and identity metadata"):
        pipeline.run_evaluation({"dataset": {"name": "mitbih"}, "evaluation": evaluation(False)},
                                lambda: pytest.fail("model built"), X, y, records)
    with pytest.raises(ValueError, match="100"):
        resolve_split(ds, evaluation(), m[4:], X[4:], y[4:], records[4:])
    with pytest.raises(ValueError, match="metadata"):
        resolve_split(ds, evaluation(), None, X, y, records)
    with pytest.raises(ValueError, match="length"):
        resolve_split(ds, evaluation(), m, X[:-1], y, records)
    with pytest.raises(ValueError, match="Record groups"):
        resolve_split(ds, evaluation(), m, X, y, records[::-1])
    with pytest.raises(ValueError, match="Subject mismatch"):
        resolve_split(ds, evaluation(), replace(m, subject_ids=m.subject_ids[::-1]), X, y, records)
    with pytest.raises(ValueError, match="annotation positions"):
        resolve_split(ds, evaluation(), replace(m, sample_positions=m.sample_positions + 1),
                      X, y, records)


def test_every_ecg_yaml_loads_and_has_matching_strict_counterpart():
    root = Path(__file__).resolve().parents[1] / "configs"
    count = 0
    for path in root.glob("ecg_*.yaml"):
        cfg = pipeline.load_config(path)
        ds = pipeline.build_dataset(cfg["dataset"])
        pipeline.make_feature_factory(cfg, ds)()
        pipeline.make_model_factory(cfg)()
        if path.stem.endswith("_strict") or "evaluation" not in cfg:
            continue
        count += 1
        strict = pipeline.load_config(path.with_name(path.stem + "_strict.yaml"))
        assert protocol_records(ds, cfg["evaluation"]) == (CONVENTIONAL, DS1, DS2)
        assert protocol_records(ds, strict["evaluation"]) == (STRICT, DS1, DS2_STRICT)
        assert strict == {**cfg, "experiment": cfg["experiment"] + "_strict",
                          "evaluation": evaluation(), "output_dir": "outputs/part1a"}
    assert count == len(list(root.glob("ecg_*_strict.yaml"))) == 10
