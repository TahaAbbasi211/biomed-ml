"""Aggregate the two locked external runs and inspect failure modes without retuning."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import binomtest

from biomed.datasets.external import INVENTORIES, incart_references, siena_record, verified_cohort
from biomed.evaluation.eeg_generalization import past_high_scores
from biomed.evaluation.external import archive_hashes, ecg_summary, eeg_summary, score_incart
from biomed.evaluation.generalization import fixed_tree
from biomed.evaluation.probabilities import validate_proba
from biomed.evaluation.seizure_events import score_record, summarize

ROOT = Path(__file__).resolve().parents[1]
PLAN = "c0f2a2f8e95978403a2e9287b6e946f7313817af9987acbdccc370ce706c394f"
# Original immutable archives predate the sidecar. Never write into those runs.
PILOT = {
    "eeg": {
        "predictions.npz": "0bd4ac18b55a933c347d5daab7066bdb5c2743243b57e9b7285f867a62e2b9bf",
        "patients.json": "7520d45770c1496527eb0c2740a034244174eff7e255a9ed8a2e59c81d97f834",
        "summary.json": "31d464b14c7515b50e8f83ddf39ef37827d73693f42c84e63be0ad5977f106b9",
    },
    "ecg": {
        "predictions.npz": "a2907afb2f9bdfbee460b57f6258d47eacacb57b6d3fa1cc86ff5db107ee4c50",
        "patients.json": "dfe07a4568043faa0ea385d02b11b343ffcef508341e543efbeb5d9eefa3e374",
        "summary.json": "978c6e41bf53a05629a7897dd73e2834eb35a7cedbfe983dd09a155c2b87481a",
    },
}


def check_membership(cohort, patients, arrays, eeg):
    if ({s: v["record"] for s, v in patients.items()} != {s: r for r, s in cohort.items()}
            or len(cohort) != len(patients)):
        raise ValueError("Wrong patient-to-record assignment")
    suffixes = ["_proba", "_available_at"] if eeg else ["_proba", "_available_at", "_anchor", "_label"]
    expected = {key + suffix for key in cohort for suffix in suffixes}
    if set(arrays) != expected or len(arrays) != len(expected):
        raise ValueError("Incorrect prediction archive keys")


def check_metrics(report, rebuilt):
    if {k: v for k, v in report.items() if k != "shift"} != rebuilt:
        raise ValueError("Summary differs from verified replay")


def validate_eeg(report, patients, arrays, folder):
    """Report raw scores at decision boundaries inside annotated intervals."""
    replay, event_scores = [], []
    for row in patients.values():
        key = row["record"]
        p = arrays[key + "_proba"]
        times = arrays[key + "_available_at"]
        _, events, clock = siena_record(folder, key)
        if (times.dtype.kind != "i" or not np.array_equal(times, np.arange(1, len(p)+1) * 1024)
                or clock != row["clock"] or len(p) * 4 != clock["seconds"]):
            raise ValueError("Unexpected decision times")
        if len(events) != 1:
            raise ValueError("Exact binomial diagnostic requires one event per participant")
        result = score_record(past_high_scores(p), .50, events)
        if result != row["replay"]:
            raise ValueError("Inconsistent local warning timeline")
        replay.append(result)
        for start, stop in events:
            event_scores.extend(p[(times >= start) & (times < stop)])
    pooled = summarize(replay)
    if pooled != report["pooled"] or not event_scores:
        raise ValueError("Incorrect EEG totals or no event decisions")
    check_metrics(report, eeg_summary(patients))
    bounds = binomtest(pooled["detected"], pooled["events"]).proportion_ci(method="exact")
    return dict(decisions_inside_events=len(event_scores), maximum_raw_score=float(max(event_scores)),
                at_or_above_gate=int(np.sum(np.asarray(event_scores) >= .5)),
                patients_with_false_alarms=sum(summarize([r])["false"] > 0 for r in replay),
                illustrative_iid_binomial_95=[float(bounds.low), float(bounds.high)])


def check_clocks(anchors, clocks):
    """INCART input has 647999 samples and the detector has a trailing 65-sample search."""
    if (anchors.ndim != 1 or anchors.shape != clocks.shape or anchors.dtype.kind != "i"
            or clocks.dtype.kind != "i" or np.any(anchors < 90) or np.any(clocks < 155)
            or np.any(clocks > 647999) or np.any(np.diff(anchors) < 83)
            or np.any(np.diff(clocks) <= 0) or np.any(clocks <= anchors)
            or np.any(clocks - anchors > 65)):
        raise ValueError("Impossible candidate clock")


def validate_ecg(report, patients, arrays, folder):
    """Rebuild counts from stored decisions and expose concentration of reference support."""
    tables = []
    for row in patients.values():
        key = row["record"]
        y = arrays[key + "_label"]
        p = validate_proba(arrays[key + "_proba"], n_rows=len(y), n_classes=4)
        anchors = arrays[key + "_anchor"]
        clocks = arrays[key + "_available_at"]
        check_clocks(anchors, clocks)
        if anchors.shape != y.shape or y.dtype.kind != "i" or not np.isin(y, range(-2, 4)).all():
            raise ValueError("Invalid prediction alignment")
        times, labels, excluded, outside = incart_references(folder / key)
        frames = [SimpleNamespace(anchor=int(t)) for t in anchors]
        matched, pipeline, detection = score_incart(frames, p, times, labels)
        if (not np.array_equal(y, matched) or pipeline != row["pipeline"]
                or detection != row["detector"] or excluded != row["excluded"]
                or outside != row["pre_start"]):
            raise ValueError("INCART reference alignment mismatch")
        table = np.zeros((5, 5), int)
        for category, pred in zip(y, p.argmax(axis=1)):
            if category != -2:
                table[4 if category == -1 else category, pred] += 1
        table[:4, 4] = [row["pipeline"]["per_class"][c]["support"] for c in "NSVF"]
        table[:4, 4] -= table[:4, :4].sum(axis=1)
        if table.min() < 0 or table.tolist() != row["pipeline"]["matrix"]:
            raise ValueError("Inconsistent person-level matrix")
        tables.append(table)
    tables = np.asarray(tables)
    if tables.sum(axis=0).tolist() != report["matrix"]:
        raise ValueError("Incorrect pooled matrix")
    check_metrics(report, ecg_summary(patients, arrays))
    result = {}
    for i, label in enumerate("NSVF"):
        n = tables[:, i].sum(axis=1)
        hits = tables[:, i, i]
        result[label] = dict(eligible=int((n > 0).sum()), largest_support=int(n.max()),
                             patients_without_hit=int(((n > 0) & (hits == 0)).sum()))
    return result


def aggregate(root, inputs=None):
    """Public output contains only cohort summaries and post hoc diagnostics."""
    result = {}
    inputs = root if inputs is None else inputs
    protocol = (ROOT / "docs/EXTERNAL_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(protocol).hexdigest() != PLAN:
        raise ValueError("Changed external protocol")
    for mode, name, size, validate in (("eeg", "siena", 4, validate_eeg),
                                       ("ecg", "inc", 32, validate_ecg)):
        folder = root / mode
        sidecar = folder / "integrity.json"
        expected = json.loads(sidecar.read_bytes()) if sidecar.exists() else PILOT[mode]
        if archive_hashes(folder) != expected:
            raise ValueError("Unverified or changed local experiment artifacts")
        eeg = mode == "eeg"
        cohort = verified_cohort(inputs, eeg)
        report = json.loads((folder / "summary.json").read_bytes())
        patients = json.loads((folder / "patients.json").read_bytes())
        if (report["protocol_sha256"] != PLAN
                or report["source"]["parameters"] != fixed_tree(binary=eeg).get_params()
                or report["source"]["iterations"] != (40 if eeg else 50)
                or report["source"]["subjects"] != (10 if eeg else 22)
                or report["target_inventory_sha256"] != INVENTORIES[name]
                or report["recordings"] != size or report["results"]["subjects"] != size
                or len(patients) != size or len({v["record"] for v in patients.values()}) != size):
            raise ValueError("Unexpected protocol or incomplete population")
        with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
            check_membership(cohort, patients, arrays, eeg)
            report["post_hoc_diagnostics"] = validate(report["results"], patients, arrays, inputs / name)
        result[mode] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help="Verified input directory if separate from --root")
    args = parser.parse_args()
    root = args.root
    if (ROOT / "outputs/part7").resolve() not in root.resolve().parents:
        parser.error("Use a local run below outputs/part7")
    text = json.dumps(aggregate(root, args.inputs), allow_nan=False, indent=2)
    with (root / "external_validation_summary.json").open("x", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
