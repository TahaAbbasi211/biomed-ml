"""Separate changes in frozen inference from changes after EEG refitting on chb22."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from biomed.evaluation.chbmit_events import _predict
from biomed.evaluation.eeg_generalization import load_snapshot


def compare(first, second, outcomes):
    """Compare grids with identical patient splits and labels. Do not select any parameter."""
    if [r.record for r in first] != [r.record for r in second] or not first:
        raise ValueError("Mismatched recordings")
    for a, b in zip(first, second):
        if a.subject != b.subject or not np.array_equal(a.labels, b.labels):
            raise ValueError("Grid membership changed")
    print("Maximum absolute feature change",
          max(float(abs(a.features - b.features).max()) for a, b in zip(first, second)))
    with np.load(outcomes[0], allow_pickle=False) as x, np.load(outcomes[1], allow_pickle=False) as y:
        keys = [r.record for r in first]
        if set(x.files) != set(y.files) or set(x.files) != set(keys):
            raise ValueError("Incomplete coverage")
        p, q = (np.concatenate([scores[k] for k in keys]) for scores in (x, y))
        print("All patients, largest score change after refitting", float(abs(p - q).max()))
        for t in (.5, .99):
            print("Crossings", t, int(np.sum((p >= t) != (q >= t))))
        target = "chb22"
        train = [r for r in first if r.subject != target]
        test = [r for r in second if r.subject == target]
        fixed = _predict(train, test)
        base = np.concatenate([x[r.record] for r in test])
        for name, scores in (("Frozen training grid", fixed), ("Refitted", y)):
            other = np.concatenate([scores[r.record] for r in test])
            print(target, name, float(abs(other - base).max()),
                  "crossings at 0.99", int(np.sum((base >= .99) != (other >= .99))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "quality", "primary", "secondary", "grid", "other-grid"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--quality-sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        inputs, archives = [], []
        for grid, output in ((args.grid, args.primary), (args.other_grid, args.secondary)):
            digest = json.loads((output / "summary.json").read_bytes())["eeg"]["snapshot_sha256"]
            records, _ = load_snapshot(args.pilot, args.quality, args.quality_sha256, grid, digest)
            inputs.append(records)
            archives.append(output / "reference.npz")
        compare(*inputs, archives)
