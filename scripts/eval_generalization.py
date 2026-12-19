"""Evaluate the frozen Part 5 comparisons. Write only to an unused local directory."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from biomed.evaluation.eeg_generalization import distributions, load_snapshot, run_eeg_arm
from biomed.evaluation.generalization import association, paired_change, shift_summary
from biomed.evaluation.seizure_events import paired_patient_differences

ROOT = Path(__file__).resolve().parents[1]


def write(directory, name, data):
    with (directory / (name + ".json")).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def eeg(args):
    records, coverage = load_snapshot(args.pilot, args.quality, args.quality_sha256,
                                      args.snapshot, args.snapshot_sha256)
    result = {"snapshot_sha256": args.snapshot_sha256, "quality_sha256": args.quality_sha256,
              "subjects": coverage["subjects"], "windows": coverage["windows"], "arms": {}}
    profiles = distributions(records)
    write(args.output, "distributions", profiles)
    result["shift"] = shift_summary(profiles)
    for name in ("reference", "tree", "past"):
        start = perf_counter()
        summary, folds, scores = run_eeg_arm(records, name)
        patients = {f["test"]: f for f in folds}
        write(args.output, name, patients)
        with (args.output / (name + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, **scores)
        summary["elapsed_s"] = perf_counter() - start
        result["arms"][name] = summary
        summary["associations"] = {}
        for stratum, key in (("background", "false_per_h"), ("ictal", "sensitivity")):
            summary["associations"][key] = association(
                {s: profiles[s][stratum]["distance"] for s in patients},
                {s: f["policies"]["nested"]["summary"][key] for s, f in patients.items()})
        if name == "reference":
            reference = patients
        else:
            summary["minus_reference"] = {
                policy: paired_patient_differences([
                    (reference[s]["policies"][policy]["summary"],
                     patients[s]["policies"][policy]["summary"]) for s in sorted(reference)],
                    draws=2000, seed=42) for policy in ("fixed", "nested")}
            for metric in ("brier", "log_loss", "ece"):
                summary["minus_reference"][metric] = paired_change(*[
                    {s: f["profile"]["calibration"][metric] for s, f in arm.items()}
                    for arm in (reference, patients)])
        print(name, summary["nested"]["pooled"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=("eeg", "ecg"))
    parser.add_argument("--output", required=True, type=Path)
    for arg in ("pilot", "quality", "snapshot"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--quality-sha256")
    parser.add_argument("--snapshot-sha256")
    args = parser.parse_args()
    if (ROOT / "outputs/part5").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part5/")
    if args.modality == "eeg" and not all((args.pilot, args.quality, args.snapshot,
                                            args.quality_sha256, args.snapshot_sha256)):
        parser.error("EEG requires the pilot, QC and snapshot paths and both digests")
    args.output.mkdir(parents=True)
    result = {
        "protocol_sha256": hashlib.sha256((ROOT / "docs/GENERALIZATION_PROTOCOL.md").read_bytes()
                                          .replace(b"\r\n", b"\n")).hexdigest(),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "seed": 42, "versions": {"python": platform.python_version(),
                                 **{k: version(k) for k in ("numpy", "scipy", "scikit-learn", "wfdb")}},
    }
    start = perf_counter()
    with threadpool_limits(limits=1):
        if args.modality == "eeg":
            result["eeg"] = eeg(args)
        else:
            from biomed.evaluation.ecg_generalization import evaluate_ds1
            result["ecg"], patients, scores = evaluate_ds1()
            write(args.output, "patients", patients)
            with (args.output / "scores.npz").open("xb") as stream:
                np.savez_compressed(stream, **scores)
    result["elapsed_s"] = perf_counter() - start
    write(args.output, "summary", result)


if __name__ == "__main__":
    main()
