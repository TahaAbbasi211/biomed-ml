"""Extract a bounded, local-only CHB-MIT causal feature snapshot for Part 5."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from biomed.datasets.chbmit import DEFAULT_ROOT
from biomed.evaluation.causal_replay import replay_eeg
from biomed.evaluation.chbmit_events import load_pilot
from biomed.streaming import EEGStream

ROOT = Path(__file__).resolve().parents[1]


def prepare(pilot, quality, quality_sha256, output, records_per_block=1):
    if (ROOT / "outputs/part5").resolve() not in output.resolve().parents:
        raise ValueError("Keep features under outputs/part5/")
    start = perf_counter()
    records, coverage = load_pilot(pilot, quality, quality_sha256)
    plan = json.loads((pilot / "plan.json").read_bytes())
    files = {f["record"]: f for f in plan["records"]}
    background = ROOT / "outputs/part2/background-v1"
    output.mkdir(parents=True)
    total = 0
    shards = {}
    for r in records:
        info = files[r.record]
        root = background if info["annotation"] == "zero_declared" else DEFAULT_ROOT
        x, samples, _ = replay_eeg(root / r.record, r.record, info["sha256"],
                                  records_per_block=records_per_block)
        if x.shape != r.features.shape or not np.isfinite(x).all():
            raise ValueError("Invalid feature grid")
        total += samples
        path = output / (Path(r.record).name + ".npz")
        with path.open("xb") as f:
            np.savez(f, record=r.record, subject=r.subject, start=np.arange(len(x)) * 1024, x=x)
        shards[r.record] = hashlib.sha256(path.read_bytes()).hexdigest()
    if total != coverage["file_s"] * EEGStream.fs:
        raise ValueError("Inconsistent exposure")
    manifest = dict(schema=EEGStream.schema, quality_sha256=quality_sha256, shards=shards,
                    records_per_block=records_per_block,
                    seconds=perf_counter() - start)
    raw = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    with (output / "manifest.json").open("xb") as stream:
        stream.write(raw)
    print("Snapshot SHA-256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "quality", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--quality-sha256", required=True)
    parser.add_argument("--records-per-block", type=int, choices=[1, 32], default=1)
    with threadpool_limits(limits=1):
        prepare(**vars(parser.parse_args()))
