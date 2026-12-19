"""Audit the exposed Part 7 pilot without fitting on targets or selecting operating points."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import wfdb

from biomed.datasets.chbmit import _edf_layout
from biomed.datasets.external import ELECTRODES, SIENA, incart_references, montage, siena_files, siena_record
from biomed.datasets.mitbih import DS1
from biomed.evaluation.eeg_generalization import load_snapshot
from biomed.evaluation.external import siena_features
from biomed.evaluation.external_review import (
    class_errors, confidence_audit, feature_diagnostics, match_clocks, summarize_eeg,
)
from biomed.evaluation.ecg_generalization import classification_metrics

if __package__:
    from .analyse_patient_statistics import fingerprint
    from .eval_external_pilot import QC_SHA, SNAPSHOT
    from .report_external_pilot import aggregate
else:
    from analyse_patient_statistics import fingerprint
    from eval_external_pilot import QC_SHA, SNAPSHOT
    from report_external_pilot import aggregate

ROOT = Path(__file__).resolve().parents[1]
PLAN = "d982b879e8e549c6ed49cfb9032b52b9ece5798aff254ca0828bc041a490cde8"


def read(path):
    return json.loads(path.read_bytes())


def study_content(reports):
    """Keep the exact scientific record while allowing a fresh checkout and run time."""
    content = {}
    for mode in ("eeg", "ecg"):
        row = dict(reports[mode])
        for field in ("git_head", "dirty", "versions", "elapsed_s"):
            row.pop(field)
        row["source"] = dict(row["source"])
        row["source"].pop("prepare_and_fit_s")
        content[mode] = row
    return content


def check_replay(original, repeat):
    """Check all rows and predictions without comparing environment-dependent runtimes."""
    verified = {}
    for mode in ("eeg", "ecg"):
        before, after = [read(root / mode / "summary.json") for root in (original, repeat)]
        for report in (before, after):
            report["source"].pop("prepare_and_fit_s")
        if (before["source"] != after["source"] or before["results"] != after["results"]
                or before["protocol_sha256"] != after["protocol_sha256"]
                or before["target_inventory_sha256"] != after["target_inventory_sha256"]
                or read(original / mode / "patients.json") != read(repeat / mode / "patients.json")):
            raise ValueError("Repeated study disagrees with pilot")
        with (np.load(original / mode / "predictions.npz", allow_pickle=False) as a,
              np.load(repeat / mode / "predictions.npz", allow_pickle=False) as b):
            if set(a) != set(b) or any(not np.array_equal(a[k], b[k]) for k in a):
                raise ValueError("Replayed predictions or clocks differ")
            verified[mode] = dict(identical_arrays=len(a), elapsed_s=after["elapsed_s"])
    return verified


def raw_qc(folder, record, seconds):
    edf, info = [folder / k for k in siena_files(record)]
    with edf.open("rb") as f:
        header = f.read(256)
        labels = [f.read(16).decode().strip() for _ in range(int(header[252:256]))]
    names = montage(labels, info.read_text(encoding="latin1"))
    raw, _, _, layout = _edf_layout(edf, names, strict=True)
    total = constant = rails = 0
    for section, low, *_ in layout:
        if low != -32768:
            raise ValueError("Unexpected Siena ADC minimum")
        x = raw[:seconds, section].reshape(-1, 2048)
        total += len(x)
        constant += int(np.sum(x.max(axis=1) == x.min(axis=1)))
        rails += int(np.count_nonzero((x == -32768) | (x == 32767)))
    if total != len(ELECTRODES)*seconds//4:
        raise ValueError("Incorrect electrode coverage")
    return np.array([total, constant, rails])


def target_rows(root, qc):
    """Rebuild features only. The probabilities are the original archived scores."""
    folder = root / "siena"
    with np.load(root / "eeg/predictions.npz", allow_pickle=False) as archive:
        for record in SIENA:
            blocks, events, clock = siena_record(folder, record)
            qc[:] += raw_qc(folder, record, clock["seconds"])
            x = siena_features(blocks, record, clock["seconds"])
            yield archive[record + "_proba"], x, events


def eeg_diagnostics(args):
    records, _ = load_snapshot(args.pilot, args.quality, QC_SHA, args.run / "part4_grid", SNAPSHOT)
    folder = args.run / "primary"
    expected = read(ROOT / "docs/generalization_review_summary.json")["eeg"]["archive_sha256"]
    if fingerprint(folder, [p.name for p in folder.iterdir()]) != expected:
        raise ValueError("Part 5 OOF archive changed")
    with np.load(folder / "tree.npz", allow_pickle=False) as scores:
        source, x = summarize_eeg((scores[r.record], r.features, r.events) for r in records)
    qc = np.zeros(3, dtype=int)
    target, y = summarize_eeg(target_rows(args.root, qc))
    return dict(chb_oof=source, siena=target, ictal_features=feature_diagnostics(x, y),
                channel_frames=int(qc[0]), constant_channel_frames=int(qc[1]),
                rail_samples=int(qc[2]), digital_samples=int(qc[0])*2048)


def ecg_diagnostics(root, development):
    histories = read(root / "ecg/patients.json")
    tables, predictions, truth, offsets = {}, [], [], []
    direct = np.zeros((5, 5), dtype=int)
    changed = 0
    with np.load(root / "ecg/predictions.npz", allow_pickle=False) as arrays:
        target = confidence_audit(arrays, [row["record"] for row in histories.values()])
        for subject in sorted(histories):
            row = histories[subject]
            key = row["record"]
            path = root / "inc" / key
            ann = wfdb.read_annotations(str(path), annotator="atr")
            native = np.array([int(t) for t, c in zip(ann.sample, ann.symbol, strict=True)
                               if t >= 0 and c != "+"], dtype=np.int64)
            anchors = arrays[key + "_anchor"]
            times, codes, _, _ = incart_references(path)
            if not np.array_equal((native * 360 + 128) // 257, times):
                raise ValueError("Native beat reference mismatch")
            original, exact = [match_clocks(anchors, native, rounded=v) for v in (True, False)]
            changed += int((original != exact).sum())
            labels = np.where(original >= 0, codes[original], -1)
            if not np.array_equal(labels, arrays[key + "_label"]):
                raise ValueError("Reconstructed labels differ")
            delta = np.where(original >= 0, (anchors/360 - native[original]/257)*1000, np.nan)
            offsets.extend(delta)
            p = arrays[key + "_proba"]
            predictions.extend(p)
            truth.extend(labels)
            tables[subject] = row["pipeline"]["matrix"]
            alt = np.where(exact >= 0, codes[exact], -1)
            support = np.bincount(codes[codes >= 0], minlength=4)
            direct += classification_metrics(alt, p, support, end_to_end=True)["matrix"]
    result = dict(native_clock_changed_pairs=changed, native_clock_matrix=direct.tolist())
    expected = read(ROOT / "docs/patient_statistics_summary.json")["provenance"]["review_ecg"]
    if fingerprint(development, ["scores.npz", "patients.json"]) != expected:
        raise ValueError("Unexpected DS1 score archive")
    with np.load(development / "scores.npz", allow_pickle=False) as archive:
        result["secondary_matched_confidence"] = dict(ds1_oof=confidence_audit(archive, DS1),
                                                     incart=target)
    for i, key in ((1, "S"), (3, "F")):
        result[key] = class_errors(tables, np.asarray(predictions), np.asarray(truth),
                                   np.asarray(offsets), i)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "repeat", "pilot", "quality", "run", "development", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if (ROOT / "outputs/part7").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory below outputs/part7")
    if args.repeat.resolve() == args.root.resolve():
        parser.error("Use a separate replay")
    plan = (ROOT / "docs/EXTERNAL_REVIEW_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(plan).hexdigest() != PLAN:
        raise ValueError("Review protocol changed")
    expected = study_content(read(ROOT / "docs/external_validation_summary.json"))
    for folder in (args.root, args.repeat):
        if study_content(aggregate(folder, args.root)) != expected:
            raise ValueError("Study differs from published pilot")
    report = dict(review_plan_sha256=PLAN, scope="Post hoc checks on exposed pilot cases",
                  replication=check_replay(args.root, args.repeat))
    report["ecg"] = ecg_diagnostics(args.root, args.development)
    report["eeg"] = eeg_diagnostics(args)
    args.output.mkdir(parents=True)
    with (args.output / "review.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
