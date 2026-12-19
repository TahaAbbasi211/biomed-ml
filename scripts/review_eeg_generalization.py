"""Re-score the original held-out EEG timelines and audit policy transfer."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from biomed.datasets.chbmit_artifacts import checked_flags, load_index
from biomed.evaluation.chbmit_event_review import (
    _summarize_reviews, _validate_folds, diagnose, replay,
)
from biomed.evaluation.chbmit_events import FIXED
from biomed.evaluation.eeg_generalization import past_high_scores, sensitivity_constrained_threshold
from biomed.evaluation.seizure_events import (
    paired_patient_differences, patient_statistics, score_record, summarize,
)

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("reference", "tree", "past")


def archive_digest(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def review_arm(patients, archive, index, qc, original):
    """Freeze each selection before accessing the held-out scores or events."""
    selections = {s: sensitivity_constrained_threshold(f["selection"]["candidates"])
                  for s, f in patients.items()}
    if any(s != f["test"] for s, f in patients.items()) or set(archive) != set(index):
        raise ValueError("Wrong patient or score membership")
    _validate_folds(list(patients.values()), index)
    local = {}
    for subject, fold in patients.items():
        local[subject] = {"selection": selections[subject]}
        for policy, threshold in (("fixed", FIXED), ("nested", fold["selection"]["threshold"]),
                                  ("floor", selections[subject]["threshold"]), ("adaptive", FIXED)):
            records = {}
            details = {}
            for key in fold["policies"]["fixed"]["records"]:
                p = archive[key]
                flags, labels = qc[key]
                if p.shape != labels.shape:
                    raise ValueError("Wrong EEG timeline length")
                signal = past_high_scores(p) if policy == "adaptive" else p
                events = index[key]["events"]
                record = score_record(signal, threshold, events)
                if replay(signal, events, threshold, 2) != record:
                    raise ValueError("Independent alert replay disagrees")
                if policy in ("fixed", "nested") and fold["policies"][policy]["records"][key] != record:
                    raise ValueError("Original event log disagrees with scores")
                records[key] = record
                detail = diagnose(signal, flags, threshold, record)
                if policy == "adaptive":
                    for miss in detail["misses"]:
                        miss["peak_binary_decision"] = miss.pop("peak")
                details[key] = detail
            local[subject][policy] = {"summary": summarize(records.values()), "records": records,
                                      "errors": details, **_summarize_reviews(details.values())}
    result = {"floor_failures": sum(not v["floor_met"] for v in selections.values()),
              "budget_failures": sum(not v["budget_met"] for v in selections.values()),
              "selected": {str(t): sum(v["threshold"] == t for v in selections.values())
                           for t in sorted({v["threshold"] for v in selections.values()})}}
    for policy in ("fixed", "nested", "floor", "adaptive"):
        rows = [v[policy] for v in local.values()]
        total = summarize(r for row in rows for r in row["records"].values())
        if policy in ("fixed", "nested"):
            if total != original[policy]["pooled"]:
                raise ValueError("Changed original event results")
            continue
        clusters = {s: list(row[policy]["records"].values()) for s, row in local.items()}
        stats = patient_statistics(clusters)
        stats["paired_vs_nested"] = paired_patient_differences(
            [(local[s]["nested"]["summary"], local[s][policy]["summary"]) for s in sorted(local)],
            2000, 42)
        stats["worst_false_per_h"] = max(row["summary"]["false_per_h"] for row in rows)
        stats["patients_detecting_none"] = sum(row["summary"]["sensitivity"] == 0 for row in rows)
        stats["errors"] = _summarize_reviews(d for row in rows for d in row["errors"].values())
        result[policy] = stats
    return result, local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "quality", "original", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--quality-sha256", required=True)
    parser.add_argument("--archive-sha256", required=True)
    args = parser.parse_args()
    if (ROOT / "outputs/part5").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part5/")
    start = perf_counter()
    if archive_digest(args.original) != args.archive_sha256:
        raise ValueError("Unverified original OOF archive")
    summary = json.loads((args.original / "summary.json").read_bytes())["eeg"]
    if summary["quality_sha256"] != args.quality_sha256:
        raise ValueError("Wrong QC cohort")
    index = load_index(args.quality, args.quality_sha256, json.loads((args.pilot / "plan.json").read_bytes()))
    qc = {k: checked_flags(args.quality, r)[:2] for k, r in index.items()}
    args.output.mkdir(parents=True)
    review = {"archive_sha256": args.archive_sha256, "quality_sha256": args.quality_sha256}
    for arm in ARMS:
        folds = json.loads((args.original / (arm + ".json")).read_bytes())
        with np.load(args.original / (arm + ".npz"), allow_pickle=False) as data:
            result, local = review_arm(folds, dict(data), index, qc, summary["arms"][arm])
        with (args.output / (arm + ".json")).open("x", encoding="utf-8") as f:
            json.dump(local, f, indent=2, allow_nan=False)
        review[arm] = result
        print(arm, [(name, result[name]["pooled"]["detected"], result[name]["pooled"]["false"])
                    for name in ("floor", "adaptive")])
    review["elapsed_s"] = perf_counter() - start
    with (args.output / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(review, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
