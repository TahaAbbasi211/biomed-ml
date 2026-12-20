"""Audit local Part 5 OOF files and build per-patient tables without exposing signals."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from biomed.datasets.mitbih import DS1, subject_ids_for
from biomed.evaluation.ecg_generalization import classification_metrics
from biomed.evaluation.generalization import calibration
from biomed.evaluation.seizure_events import score_record, summarize

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def eeg_table(folder, raw, summary):
    rows = []
    profiles = read(folder / "distributions.json")
    subjects = set(profiles)
    check(subjects == set(raw) and len(subjects) == summary["subjects"], "Wrong EEG cohort")
    for arm, result in summary["arms"].items():
        patients = read(folder / (arm + ".json"))
        check(set(patients) == subjects, "Incomplete folds")
        pooled = {"nested": {}, "fixed": {}}
        with np.load(folder / (arm + ".npz"), allow_pickle=False) as archive:
            for subject, fold in patients.items():
                train = subjects - {subject}
                check(fold["test"] == subject and set(fold["train"]) == train, "Outer overlap")
                inner = fold["selection"]["inner"]
                check(len(inner) == len(train) and {f["test"] for f in inner} == train and all(
                    set(f["train"]) == train - {f["test"]} for f in inner), "Inner overlap")
                for name, records in pooled.items():
                    policy = fold["policies"][name]
                    t = fold["selection"]["threshold"] if name == "nested" else .5
                    check(policy["threshold"] == t, "Inconsistent threshold")
                    for key, record in policy["records"].items():
                        events = [(e["start"], e["end"]) for e in record["events"]]
                        check(key not in records and score_record(archive[key], t, events) == record,
                              "Duplicate record or incorrect event log")
                        records[key] = record
                    check(summarize(policy["records"].values()) == policy["summary"], "EEG summary")
                    rows.append(dict(subject=subject, arm=arm, policy=name, threshold=t,
                                     **policy["summary"], **fold["profile"]["calibration"],
                                     **raw[subject]["median"], raw_shift=raw[subject]["shift"]["distance"],
                                     **{k + "_shift": v["distance"] for k, v in profiles[subject].items()}))
            for name, records in pooled.items():
                check(set(records) == set(archive.files) and
                      summarize(records.values()) == result[name]["pooled"], "Incomplete EEG coverage")
    return rows


def ecg_table(folder, raw, summary):
    patients = read(folder / "patients.json")
    check(set(patients) == set(raw) == set(subject_ids_for(DS1)), "Wrong ECG cohort")
    rows = []
    matrices = {}
    with np.load(folder / "scores.npz", allow_pickle=False) as data:
        for subject, info in patients.items():
            r = info["record"]
            check(r in DS1 and subject_ids_for([r])[0] == subject and
                  set(info["training"]) == set(patients) - {subject}, "ECG overlap")
            y = data[r + "_label"]
            pos = data[r + "_anchor"]
            check(len(y) == len(pos) == info["detectors"]["reference"]["candidates"]
                  and (np.diff(pos) > 0).all(), "Misaligned candidate clock")
            for arm in ("reference", "past"):
                p = data[r + "_" + arm]
                quality = calibration(y[y >= 0], p[y >= 0])
                check(quality == info[arm]["calibration"], "Inconsistent probability metrics")
                support = [info[arm]["pipeline"]["per_class"][k]["support"] for k in "NSVF"]
                for scope in ("matched", "pipeline"):
                    scores = classification_metrics(y, p, support, end_to_end=scope == "pipeline")
                    check(scores == info[arm][scope], "Inconsistent ECG table")
                    matrices.setdefault((arm, scope), []).append(scores["matrix"])
                    rows.append(dict(subject=subject, record=r, arm=arm, scope=scope,
                                     macro_nsv=scores["macro_nsv"], macro_nsvf=scores["macro_nsvf"],
                                     **{c + "_" + k: v for c, m in scores["per_class"].items()
                                        for k, v in m.items()},
                                     **{"matched_" + k: v for k, v in quality.items()},
                                     **raw[subject]["median"], raw_shift=raw[subject]["shift"]["distance"],
                                     **{k + "_shift": v["distance"] for k, v in info["shift"].items()}))
    for (arm, scope), tables in matrices.items():
        check(np.array_equal(np.sum(tables, axis=0), summary[arm][scope]["matrix"]), "Pooled ECG")
    return rows


def plot(eeg, ecg, path):
    """Keep patient-level changes local. Order by raw distribution shift, never outcome."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    colors = {"tree": "#2166ac", "past": "#af4c12"}
    for row, (entries, metrics, titles, arms) in enumerate([
        ([r for r in eeg if r["policy"] == "nested"], ["sensitivity", "false_per_h"],
         ["EEG event sensitivity", "EEG false alarms per hour"], ["tree", "past"]),
        ([r for r in ecg if r["scope"] == "pipeline"], ["macro_nsvf", "V_recall"],
         ["ECG four-class macro-F1", "ECG ventricular recall"], ["past"]),
    ]):
        baseline = sorted([r for r in entries if r["arm"] == "reference"],
                          key=lambda r: r["raw_shift"])
        lookup = {(r["subject"], r["arm"]): r for r in entries}
        for ax, metric, title in zip(axes[row], metrics, titles):
            ax.axhline(0, color="#475569", lw=1)
            for i, arm in enumerate(arms):
                offsets = np.arange(len(baseline)) + (i - (len(arms) - 1) / 2) * .22
                changes = [lookup[r["subject"], arm][metric] - r[metric]
                           if r[metric] is not None else np.nan for r in baseline]
                ax.vlines(offsets, 0, changes, color=colors[arm], lw=2)
                ax.scatter(offsets, changes, color=colors[arm], s=28,
                           label="Tree" if arm == "tree" else "Past context")
            ax.set_title(title, loc="left", weight="bold")
            ax.set_ylabel("Change vs reference")
            ax.set_xticks(range(len(baseline)), [r.get("record", r["subject"]) for r in baseline],
                          rotation=60 if row else 35, fontsize=9)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.margins(y=.18)
    axes[0, 0].legend(frameon=False, ncol=2)
    fig.suptitle("Held-out patients ordered by increasing raw signal shift within each cohort",
                 weight="bold", fontsize=15)
    fig.supxlabel("Nested EEG alerts and end-to-end ECG. Lower false alarm rate is better. "
                  "Missing markers indicate no V references.", fontsize=10)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("eeg", "ecg", "raw", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if (ROOT / "outputs/part5").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part5/")
    eeg = read(args.eeg / "summary.json")
    ecg = read(args.ecg / "summary.json")
    raw = read(args.raw / "patients.json")
    protocol = (ROOT / "docs/GENERALIZATION_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    check(eeg["protocol_sha256"] == ecg["protocol_sha256"] == hashlib.sha256(protocol).hexdigest(),
          "Incompatible development protocols")
    shared = ("protocol_sha256", "base_commit", "dirty", "seed", "versions")
    check(all(eeg[k] == ecg[k] for k in shared), "Inconsistent run provenance")
    eeg_rows = eeg_table(args.eeg, raw["eeg"], eeg["eeg"])
    ecg_rows = ecg_table(args.ecg, raw["ecg"], ecg["ecg"])
    args.output.mkdir(parents=True)
    table(args.output / "eeg.csv", eeg_rows)
    table(args.output / "ecg.csv", ecg_rows)
    plot(eeg_rows, ecg_rows, args.output / "changes.png")
    summary = {k: eeg[k] for k in shared}
    summary.update(scope="Development LOPO only. CHB-MIT pilot and MIT-BIH DS1.",
                   raw=read(args.raw / "summary.json"))
    for name, result in (("eeg", eeg), ("ecg", ecg)):
        summary[name] = result[name]
        summary[name]["evaluation_s"] = result["elapsed_s"]
        for values in summary[name]["shift"].values():
            features = values.pop("features")
            values["largest_median"] = sorted(features.items(),
                                              key=lambda x: -x[1]["median"])[:3]
    with (args.output / "aggregate.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
