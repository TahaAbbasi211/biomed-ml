"""Refit the full causal morphology classifier on lower-gate DS1 histories."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from biomed.datasets.mitbih import CLASSES, DS1, subject_ids_for
from biomed.evaluation.ecg_generalization import (
    LowerGateMorphology, classify_fold, detector_report, outcomes, read_ds1,
)
from biomed.evaluation.generalization import describe, paired_change

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {"argmax": [1, 1, 1, 1], "v_cost": [1, 1, 2, 1]}


def review(original):
    """Match the original subjects and detector counts before any new fitting."""
    start = perf_counter()
    records, detectors = read_ds1(lower_gate=True)
    subjects = set(subject_ids_for(DS1))
    if (set(original) != subjects or len(subjects) != len(records)
            or {r.record for r in records} != set(DS1)
            or {r.subject for r in records} != subjects):
        raise ValueError("Incomplete DS1 cohort")
    for r in records:
        prior = original[r.subject]
        support = [prior["past"]["pipeline"]["per_class"][c]["support"] for c in CLASSES]
        if (prior["record"] != r.record or sorted(subjects - {r.subject}) != prior["training"]
                or prior["detectors"] != detectors[r.record] or r.support.tolist() != support
                or len(r.y) != detectors[r.record]["lower_gate"]["candidates"]
                or int((r.y == 2).sum()) != detectors[r.record]["lower_gate"]["v_found"]):
            raise ValueError("Changed membership, support or localization")

    archive, patients, oof = {}, {}, {}
    for r in records:
        scores = classify_fold(records, r.subject, len(LowerGateMorphology.feature_names))
        oof.update(scores)
        archive[r.record + "_anchor"] = r.positions
        archive[r.record + "_label"] = r.y
        archive[r.record + "_proba"] = scores[r.record]
        patients[r.subject] = dict(record=r.record, training=sorted(subjects - {r.subject}),
                                   support=r.support.tolist())
        for policy, weights in POLICIES.items():
            patients[r.subject][policy] = outcomes([r], scores, weights)

    report = dict(subjects=len(records), class_order=CLASSES, detector=detector_report(detectors),
                  schema=LowerGateMorphology.schema, weights=POLICIES, seed=42)
    prior = {s: original[s]["past"]["pipeline"] for s in subjects}
    heavy = [s for s in sorted(subjects) if prior[s]["per_class"]["V"]["support"] >= 100]
    for policy, weights in POLICIES.items():
        result = outcomes(records, oof, weights)
        current = {s: patients[s][policy]["pipeline"] for s in subjects}
        result["paired_vs_original_past"] = {}
        for metric in ("macro_nsvf", "macro_nsv", "v_recall"):
            a, b = [{s: row[metric] for s, row in group.items()} for group in (prior, current)]
            result["paired_vs_original_past"][metric] = paired_change(a, b)
            result.setdefault("patient_means", {})[metric] = describe(b[s] for s in sorted(b))
        result["high_burden"] = {"subjects": len(heavy)}
        for name, group in (("original", prior), ("review", current)):
            matrix = np.sum([group[s]["matrix"] for s in heavy], axis=0)
            result["high_burden"][name] = dict(correct=int(matrix[2, 2]),
                                                references=int(matrix[2].sum()))
        report[policy] = result
    report["elapsed_s"] = perf_counter() - start
    return report, patients, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (ROOT / "outputs/part5").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part5/")
    args.output.mkdir(parents=True)
    data = (args.original / "patients.json").read_bytes()
    with threadpool_limits(1):
        report, patients, archive = review(json.loads(data))
    report["patient_archive_sha256"] = hashlib.sha256(data).hexdigest()
    with (args.output / "scores.npz").open("xb") as f:
        np.savez_compressed(f, **archive)
    for name, values in (("patients", patients), ("summary", report)):
        with (args.output / (name + ".json")).open("x", encoding="utf-8") as f:
            json.dump(values, f, indent=2, allow_nan=False)
    for policy in POLICIES:
        print(policy, report[policy]["pipeline"]["macro_nsvf"], report[policy]["pipeline"]["v_recall"])


if __name__ == "__main__":
    main()
