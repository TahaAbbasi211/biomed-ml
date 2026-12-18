"""Named MIT-BIH protocols and checks shared by evaluation and export."""
import warnings
from dataclasses import dataclass

import numpy as np

from ..datasets.mitbih import CLASSES, DS1, DS2, DS2_STRICT, beat_ids, subject_ids_for

CONVENTIONAL = "conventional_de_chazal"
STRICT = "strict_patient_disjoint"
PROTOCOLS = {CONVENTIONAL: ("DS1", "DS2"), STRICT: ("DS1", "DS2_STRICT")}


@dataclass(frozen=True)
class RecordSplit:
    train: np.ndarray
    test: np.ndarray
    audit: dict


def partition_overlap(train_records, test_records, extra_subjects=None):
    """Report both intersections, including the records behind a shared subject."""
    train, test = set(map(str, train_records)), set(map(str, test_records))
    records = sorted(train | test)
    subjects = dict(zip(records, subject_ids_for(records, extra_subjects).tolist()))
    common = {subjects[r] for r in train} & {subjects[r] for r in test}
    return {
        "record_overlap": sorted(train & test),
        "subject_overlap": sorted(common),
        "affected_record_ids": [r for r in records if subjects[r] in common],
    }


def validate_patient_disjoint(train_records, test_records, extra_subjects=None):
    if not len(train_records) or not len(test_records):
        raise ValueError("Empty training or testing records")
    overlap = partition_overlap(train_records, test_records, extra_subjects)
    if overlap["record_overlap"] or overlap["subject_overlap"]:
        raise ValueError(f"Patient independence violated by overlap {overlap}")


def protocol_records(dataset, evaluation):
    """Resolve the legacy YAML shorthand and enforce the two named populations."""
    protocol = evaluation.get("protocol", CONVENTIONAL)
    if (evaluation.get("type") != "holdout" or not isinstance(protocol, str)
            or protocol not in PROTOCOLS):
        raise ValueError(f"Invalid MIT-BIH holdout protocol {protocol!r}")
    unexpected = set(evaluation) - {"type", "protocol", "train_groups", "test_groups", "seed"}
    if unexpected:
        raise ValueError(f"Unexpected MIT-BIH holdout options {sorted(unexpected)}")
    expected = PROTOCOLS[protocol]
    records = []
    for field in ("train_groups", "test_groups"):
        key = evaluation.get(field)
        if isinstance(key, str):
            if key not in dataset.named_splits:
                raise ValueError(f"Unknown MIT-BIH split {key!r}")
            key = dataset.named_splits[key]
        if not isinstance(key, (list, tuple)) or not key:
            raise ValueError(f"Empty or missing {field} for {protocol}")
        ids = list(map(str, key))
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate records in {field} {ids}")
        records.append(ids)
    train, test = records
    if protocol == STRICT:
        validate_patient_disjoint(train, test, dataset.extra_subjects)
    canonical_test = DS2_STRICT if protocol == STRICT else DS2
    if train != DS1 or test != canonical_test:
        raise ValueError(f"{protocol} requires {expected}. Got records {train} and {test}")
    return protocol, train, test


def validate_identities(dataset, metadata, X, y, groups):
    if metadata is None:
        raise ValueError("MIT-BIH evaluation requires sample metadata")
    metadata.validate_alignment(X, y, groups)
    records = metadata.record_ids
    expected = dataset.subject_ids(records)
    invalid = metadata.subject_ids != expected
    if invalid.any():
        raise ValueError(f"Subject mismatch for records {np.unique(records[invalid])}, "
                         f"got {np.unique(metadata.subject_ids[invalid])}, "
                         f"expected {np.unique(expected[invalid])}")
    invalid = metadata.sample_ids != beat_ids(records, metadata.sample_positions)
    if invalid.any():
        raise ValueError(f"Beat IDs disagree with annotation positions for records "
                         f"{np.unique(records[invalid])}, subjects {np.unique(expected[invalid])}")


def resolve_split(dataset, evaluation, metadata, X, y, groups):
    """Fail before any fit. Never repair an invalid split by dropping extra people."""
    protocol, train, test = protocol_records(dataset, evaluation)
    validate_identities(dataset, metadata, X, y, groups)
    records = metadata.record_ids
    missing = (set(train) | set(test)) - set(np.unique(records))
    if missing:
        raise ValueError(f"Missing required MIT-BIH records or eligible beats {sorted(missing)}")
    tr, te = np.isin(records, train), np.isin(records, test)
    overlap = partition_overlap(train, test, dataset.extra_subjects)
    if protocol == CONVENTIONAL:
        if overlap["record_overlap"] or overlap["affected_record_ids"] != ["201", "202"]:
            raise ValueError(f"Unexpected conventional split overlap {overlap}")
        warnings.warn("conventional_de_chazal shares a subject across records 201 and 202. "
                      "Only 21 DS2 subjects are unseen.", UserWarning, stacklevel=2)

    def describe(mask, ids):
        subjects = np.unique(metadata.subject_ids[mask]).tolist()
        labels = y[mask]
        return dict(record_ids=ids, subject_ids=subjects, n_records=len(ids),
                    n_subjects=len(subjects), n_samples=len(labels),
                    class_counts={c: int((labels == i).sum()) for i, c in enumerate(CLASSES)})

    a, b = describe(tr, train), describe(te, test)
    left, right = set(a["subject_ids"]), set(b["subject_ids"])
    audit = dict(protocol=protocol, train=a, test=b, **overlap,
                 n_records=len(train) + len(test), n_subjects=len(left | right),
                 n_unseen_test_subjects=len(right - left),
                 patient_disjoint=left.isdisjoint(right))
    return RecordSplit(tr, te, audit)
