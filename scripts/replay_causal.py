"""Run a new causal replay without training on historical offline feature matrices."""
import argparse
import json
import platform
import subprocess
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from biomed.datasets import chbmit, mitbih
from biomed.evaluation.causal_replay import replay_ds1, replay_eeg
from biomed.evaluation.chbmit_events import evaluate_pilot, load_pilot
from biomed.streaming import EEGStream

ROOT = Path(__file__).resolve().parents[1]


def eeg_pilot(pilot, quality, digest):
    """Reuse only validated timing, identity, labels and splits from the offline pilot."""
    records, coverage = load_pilot(pilot, quality, digest)
    plan = json.loads((pilot / "plan.json").read_bytes())
    files = {f["record"]: f for f in plan["records"]}
    background = ROOT / "outputs/part2/background-v1"
    times = []
    total = 0
    for i, record in enumerate(records):
        info = files[record.record]
        root = background if info["annotation"] == "zero_declared" else chbmit.DEFAULT_ROOT
        x, samples, durations = replay_eeg(root / record.record, record.record, info["sha256"])
        if x.shape != record.features.shape:
            raise ValueError("Causal rows do not match the verified timeline")
        records[i] = replace(record, features=x)
        times.extend(durations)
        total += samples
    if total != coverage["file_s"] * EEGStream.fs:
        raise ValueError("Incomplete EEG coverage")
    result, folds, _ = evaluate_pilot(records)
    result.update({
        "schema": EEGStream.schema, "quality_sha256": digest, "records": len(records),
        "windows": coverage["windows"], "tail_s": coverage["unscored_tail_s"],
        "subjects": coverage["subjects"], "warmup_frames_included": len(records),
        "frame_emitting_push_ms_p50_p95": (np.percentile(times, [50, 95]) * 1000).tolist(),
    })
    return result, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--quality-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (ROOT / "outputs/part4").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part4/")
    args.output.mkdir(parents=True)
    result = {
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"],
                                                           cwd=ROOT)),
        "versions": {"python": platform.python_version(),
                     **{k: version(k) for k in ("numpy", "scipy", "scikit-learn", "wfdb")}},
    }

    def write(name, data):
        with (args.output / name).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")

    with threadpool_limits(limits=1):
        start = perf_counter()
        result["ecg"], details = replay_ds1(mitbih.DEFAULT_ROOT)
        result["ecg"]["elapsed_s"] = perf_counter() - start
        write("ecg_records.json", details)
        print(result["ecg"], flush=True)
        start = perf_counter()
        result["eeg"], folds = eeg_pilot(args.pilot, args.quality, args.quality_sha256)
        result["eeg"]["elapsed_s"] = perf_counter() - start
        write("eeg_folds.json", folds)
        for policy in ("fixed", "nested"):
            print(policy, result["eeg"][policy]["pooled"])
    write("summary.json", result)


if __name__ == "__main__":
    main()
