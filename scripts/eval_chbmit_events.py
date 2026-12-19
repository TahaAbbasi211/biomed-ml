"""Run the offline event pilot on locally verified Part 2 feature and QC shards."""
import argparse
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from biomed.datasets.chbmit_quality import WIDTH
from biomed.evaluation.chbmit_event_review import archive_digest
from biomed.evaluation.chbmit_events import evaluate_pilot, load_pilot


def run(pilot, quality, quality_sha256, output):
    """Write aggregate results separately from private timelines in a fresh directory."""
    root = Path(__file__).resolve().parents[1]
    if (root / "outputs/part3").resolve() not in output.resolve().parents:
        raise ValueError("Keep per-record predictions under outputs/part3/")
    if output.exists():
        raise FileExistsError("Use a new output directory")
    start = time.perf_counter()
    records, coverage = load_pilot(pilot, quality, quality_sha256)
    with threadpool_limits(limits=1):
        report, folds, scores = evaluate_pilot(records)
    report.update({
        "protocol": "chbmit-offline-events-v1", "coverage": coverage,
        "warning_rule": "second consecutive high end to first low end, reset per file",
        "matching": "first onset inside [start, end), no collars",
        "rate_denominator": "all complete window hours",
        "limitations": "Selected discontinuous recordings, offline filters, conditional bootstrap",
        "versions": {"python": platform.python_version(),
                     **{k: version(k) for k in ("numpy", "scipy", "scikit-learn")}},
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root)),
        "evaluation_s": time.perf_counter() - start,
    })
    output.mkdir(parents=True)
    for r in records:
        with (output / (Path(r.record).name + ".oof.npz")).open("xb") as stream:
            np.savez_compressed(stream, record=r.record, subject=r.subject,
                                start_sample=np.arange(len(r.labels)) * WIDTH,
                                score=scores[r.record])
    for name, data in (("folds", folds), ("summary", report)):
        with (output / (name + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("Retain the local OOF archive SHA-256 for review", archive_digest(output))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True, help="Part 2 pilot with plan.json")
    parser.add_argument("--quality", type=Path, required=True, help="Directory with quality.json")
    parser.add_argument("--quality-sha256", required=True, help="Independently retained QC digest")
    parser.add_argument("--output", type=Path, required=True, help="New local run directory")
    args = parser.parse_args()
    result = run(**vars(args))
    for policy in ("fixed", "nested"):
        print(policy, result[policy]["pooled"])
