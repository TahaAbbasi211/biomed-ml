"""Run one modality of the Part 6 training-composition control on local inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from biomed.evaluation.ecg_generalization import read_ds1
from biomed.evaluation.eeg_generalization import load_snapshot
from biomed.evaluation.patient_refits import refit_study

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=("eeg", "ecg"))
    parser.add_argument("--output", type=Path, required=True)
    for name in ("pilot", "quality", "snapshot"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--quality-sha256")
    parser.add_argument("--snapshot-sha256")
    args = parser.parse_args()
    eeg = args.modality == "eeg"
    if (ROOT / "outputs/part6").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part6")
    if eeg and not all((args.pilot, args.quality, args.snapshot, args.quality_sha256, args.snapshot_sha256)):
        parser.error("EEG requires the Part 5 snapshot, pilot, QC and both digests")
    args.output.mkdir(parents=True)
    start = perf_counter()
    if eeg:
        records, coverage = load_snapshot(args.pilot, args.quality, args.quality_sha256,
                                          args.snapshot, args.snapshot_sha256)
        if coverage["subjects"] != 10 or coverage["windows"] != 26346:
            raise ValueError("Incomplete pilot")
    else:
        records, _ = read_ds1(lower_gate=True)
        if len({r.subject for r in records}) != 22 or sum(len(r.y) for r in records) != 51045:
            raise ValueError("Unexpected DS1 lower-gate cohort")
    report, history = refit_study(records, eeg=eeg)
    report["modality"] = args.modality
    report["elapsed_s"] = perf_counter() - start
    report["protocol_sha256"] = hashlib.sha256(
        (ROOT / "docs/STATISTICAL_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if eeg:
        report["snapshot_sha256"] = args.snapshot_sha256
    for name, data in (("patients", history), ("summary", report)):
        with (args.output / (name + ".json")).open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
