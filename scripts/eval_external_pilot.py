"""Refit a locked Part 5 model on source data only and score one complete external pilot."""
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

from biomed.datasets.external import INVENTORIES, digest, verified_cohort
from biomed.datasets.mitbih import DEFAULT_ROOT, DS1, subject_ids_for
from biomed.evaluation.ecg_generalization import read_ds1
from biomed.evaluation.eeg_generalization import load_snapshot
from biomed.evaluation.external import archive_hashes, evaluate_incart, evaluate_siena, fit_source

ROOT = Path(__file__).resolve().parents[1]
PLAN = "c0f2a2f8e95978403a2e9287b6e946f7313817af9987acbdccc370ce706c394f"
DS1_SHA = "940e30f18ca00b3f976283be84daf367ce34c41cc5bac078f63593408bbbea52"
QC_SHA = "130101f6ef1e1e6ce781bf37139bac3d0c259f4ea580c46245698b39071053f2"
SNAPSHOT = "b4af2d9207032977ac80ed835d704e0287b9c14738b2583f4fd48a6004a32e69"


def source_records(args):
    if args.modality == "eeg":
        records, data = load_snapshot(args.pilot, args.quality, QC_SHA, args.snapshot, SNAPSHOT)
        if (data["records"], data["subjects"], data["windows"]) != (30, 10, 26346):
            raise ValueError("Incomplete CHB-MIT development cohort")
        return records, SNAPSHOT
    hashes = [digest(DEFAULT_ROOT / (key + suffix))
              for key in DS1 for suffix in (".hea", ".dat", ".atr")]
    if hashlib.sha256("".join(hashes).encode()).hexdigest() != DS1_SHA:
        raise ValueError("Unexpected MIT-BIH DS1 source files")
    records, _ = read_ds1(lower_gate=True)
    if ({r.record: r.subject for r in records} != dict(zip(DS1, subject_ids_for(DS1)))
            or len(records) != 22 or sum(len(r.y) for r in records) != 51045):
        raise ValueError("Unexpected DS1 population")
    return records, DS1_SHA


def run(args):
    plan = (ROOT / "docs/EXTERNAL_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(plan).hexdigest() != PLAN:
        raise ValueError("Protocol changed")
    if (ROOT / "outputs/part7").resolve() not in args.output.resolve().parents:
        raise ValueError("Choose a fresh directory below outputs/part7")
    start = perf_counter()
    eeg = args.modality == "eeg"
    key = "siena" if eeg else "inc"
    cohort = verified_cohort(args.root, eeg)
    args.output.mkdir(parents=True)
    records, source_sha = source_records(args)
    model, source, fit = fit_source(records, cohort, eeg=eeg)
    fit["data_sha256"] = source_sha
    fit["dataset"] = "CHB-MIT pilot" if eeg else "MIT-BIH DS1"
    fit["prepare_and_fit_s"] = perf_counter() - start
    print("Source refit complete", fit["subjects"], fit["fitted_rows"], flush=True)
    del records
    evaluate = evaluate_siena if eeg else evaluate_incart
    summary, histories, arrays = evaluate(args.root / key, cohort, model, source)
    if set(histories) != set(cohort.values()) or any(
            histories[s]["record"] != r for r, s in cohort.items()):
        raise ValueError("External cohort coverage mismatch")
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    report = {
        "protocol_sha256": PLAN, "source": fit,
        "target": "Siena 1.0.0" if eeg else "INCART 1.0.0",
        "target_inventory_sha256": INVENTORIES[key],
        "recordings": len(cohort), "results": summary,
        "independence": "Separate acquisitions. No person-level cross-database linkage available.",
        "scope": "Exploratory external pilot with frozen rules. Conditional nominal intervals.",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "versions": {"python": platform.python_version(),
                     **{k: version(k) for k in ("numpy", "scipy", "scikit-learn", "wfdb")}},
        "elapsed_s": perf_counter() - start,
    }
    for name, value in (("patients", histories), ("summary", report)):
        with (args.output / (name + ".json")).open("x", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, allow_nan=False, indent=2)
            f.write("\n")
    with (args.output / "integrity.json").open("x", encoding="utf-8") as f:
        json.dump(archive_hashes(args.output), f, indent=2)
    print("External records scored", len(cohort), "elapsed seconds", round(report["elapsed_s"], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=("eeg", "ecg"))
    for name in ("root", "output", "pilot", "quality", "snapshot"):
        parser.add_argument("--" + name, type=Path, required=name in ("root", "output"))
    args = parser.parse_args()
    if args.modality == "eeg" and not all((args.pilot, args.quality, args.snapshot)):
        parser.error("EEG requires the frozen --pilot, --quality and --snapshot directories")
    with threadpool_limits(1):
        run(args)
