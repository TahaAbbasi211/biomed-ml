"""Descriptive raw-signal shifts. No labels or classifier decisions enter this analysis."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import wfdb
from threadpoolctl import threadpool_limits

from biomed.datasets import chbmit, mitbih
from biomed.datasets.chbmit_pilot import frozen_plan_json
from biomed.evaluation.causal_replay import mlii_index
from biomed.evaluation.generalization import describe, shift, shift_summary

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["centered_rms", "range", "line_length_per_sample", "low_to_total_power"]


def descriptors(x, fs):
    """Use four-second nonoverlapping blocks and median across channels.

    Channel power ratio uses 0.5–4 Hz over 0.5–40 Hz, excluding DC.
    """
    width = fs * 4
    n = x.shape[1] // width
    data = x[:, :n * width].reshape(len(x), n, width).astype(float)
    data -= data.mean(axis=-1, keepdims=True)
    power = abs(np.fft.rfft(data * np.hanning(width), axis=-1)) ** 2
    total = power[:, :, 2:161].sum(axis=-1)
    low = power[:, :, 2:17].sum(axis=-1)
    ratio = np.divide(low, total, out=np.zeros_like(total), where=total > 0)
    return np.median(np.stack([np.sqrt((data ** 2).mean(axis=-1)), np.ptp(data, axis=-1),
                     abs(np.diff(data, axis=-1)).mean(axis=-1), ratio], axis=-1), axis=0)


def profiles(signals):
    rows = {s: np.concatenate(parts) for s, parts in signals.items()}
    patients = {}
    for subject, values in rows.items():
        others = np.concatenate([x for s, x in rows.items() if s != subject])
        patients[subject] = {"windows": len(values),
                             "shift": shift(others, values, NAMES),
                             "median": dict(zip(NAMES, np.median(values, axis=0).tolist()))}
    aggregate = shift_summary({s: {"all": r["shift"]} for s, r in patients.items()})["all"]
    aggregate["patient_medians"] = {name: describe(p["median"][name] for p in patients.values())
                                    for name in NAMES}
    aggregate["windows"] = sum(len(x) for x in rows.values())
    return aggregate, patients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (ROOT / "outputs/part5").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part5/")
    args.output.mkdir(parents=True)
    plan = json.loads(frozen_plan_json(json.loads(args.plan.read_bytes())))
    signals = {}
    for row in plan["records"]:
        root = (ROOT / "outputs/part2/background-v1" if row["annotation"] == "zero_declared"
                else chbmit.DEFAULT_ROOT)
        path = root / row["record"]
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
                raise ValueError("Unexpected EDF")
        for block in chbmit.iter_chbmit_blocks(path, 32):
            if block.shape[1] >= 1024:
                signals.setdefault(row["subject"], []).append(descriptors(block, 256))
    eeg, eeg_patients = profiles(signals)
    signals = {}
    for key in mitbih.DS1:
        raw = wfdb.read_record(str(mitbih.DEFAULT_ROOT / key), layout="uniform")
        x = raw.p_signal[:, mlii_index(raw.sig_name, raw.units, raw.fs)]
        subject = str(mitbih.subject_ids_for([key])[0])
        signals.setdefault(subject, []).append(descriptors(x[None, :], 360))
    ecg, ecg_patients = profiles(signals)
    for name, data in (("patients", dict(eeg=eeg_patients, ecg=ecg_patients)),
                       ("summary", dict(eeg=eeg, ecg=ecg))):
        with (args.output / (name + ".json")).open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
