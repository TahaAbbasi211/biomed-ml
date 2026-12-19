"""Audit Part 5 clocks and identities, then compare fixed predictions by patient."""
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
import wfdb

from biomed.datasets.chbmit_artifacts import load_index
from biomed.datasets.mitbih import AAMI_MAP, CLASSES, DEFAULT_ROOT, DS1, LABEL_OF, subject_ids_for
from biomed.evaluation.chbmit_event_review import _validate_folds
from biomed.evaluation.ecg_generalization import classification_metrics
from biomed.evaluation.eeg_generalization import past_high_scores
from biomed.evaluation.patient_statistics import (
    PatientDesign, common_delay, ecg_metrics, eeg_metrics, holm,
)
from biomed.evaluation.seizure_events import score_record, summarize

ROOT = Path(__file__).resolve().parents[1]
PLAN = "97a8da030e1f2a991e80af8392605810b69a2b991126aa27af8556aac3a82907"
EEG = (("tree_fixed", "tree_adaptive"), ("logistic_adaptive", "tree_adaptive"))
ECG = (("original", "lower"), ("lower", "v_cost"))
RESERVED = ("ecg", "v_cost_minus_lower", "V_recall")
DRAWS = 20000


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(folder, names):
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode() + b"\0" + hashlib.sha256((folder / name).read_bytes()).digest())
    return digest.hexdigest()


def eeg_inputs(folder, review, index):
    """Align the same clocks, events and patients across models and regenerate onsets."""
    totals, delays = {}, {}
    for model, short in (("reference", "logistic"), ("tree", "tree")):
        folds = read(folder / (model + ".json"))
        _validate_folds(list(folds.values()), index)
        patients = read(review / (model + ".json"))
        check(set(folds) == set(patients), "Wrong EEG subjects")
        with np.load(folder / (model + ".npz"), allow_pickle=False) as archive:
            check(sorted(archive.files) == sorted(index), "Unexpected EEG score files")
            for policy in (("fixed", "adaptive") if model == "tree" else ("adaptive",)):
                name = short + "_" + policy
                totals[name], delays[name] = {}, {}
                for s, fold in folds.items():
                    records = patients[s][policy]["records"]
                    check(fold["test"] == s and set(records) == set(fold["policies"]["fixed"]["records"]),
                          "Misaligned EEG subject or recording")
                    events = {}
                    for key, row in records.items():
                        spec = index[key]
                        p = archive[key]
                        check(p.shape == (spec["windows"],), "Unexpected frame count")
                        signal = past_high_scores(p) if policy == "adaptive" else p
                        check(score_record(signal, .5, spec["events"]) == row, "Unverified EEG timeline")
                        for event in row["events"]:
                            token = (key, event["start"], event["end"])
                            check(token not in events, "Repeated event")
                            events[token] = event["latency_s"]
                    r = summarize(records.values())
                    check(r == patients[s][policy]["summary"], "Unexpected patient totals")
                    totals[name][s] = [r["events"], r["detected"], r["false"],
                                       sum(x["samples"] for x in records.values()) / 256, r["warning_s"]]
                    delays[name][s] = events
    return totals, delays


def match_labels(anchors, references):
    """Independently match candidate clocks against a common ordered annotation list."""
    if (anchors.ndim != 1 or anchors.dtype.kind not in "iu" or (anchors < 0).any()
            or np.any(anchors[1:] <= anchors[:-1])):
        raise ValueError("Invalid candidate anchors")
    positions = [t for t, _ in references]
    check(all(a < b for a, b in zip(positions, positions[1:])), "Unordered beat annotations")
    j = 0
    labels = np.full(len(anchors), -1)
    for i, t in enumerate(anchors.tolist()):
        while j < len(positions) and positions[j] < t - 54:
            j += 1
        if j < len(positions) and positions[j] <= t + 54:
            labels[i] = references[j][1]
            j += 1
    return labels


def ecg_inputs(folder, review):
    """Compare by patient and common reference beats, never by unequal candidate grids."""
    old, new = (read(p / "patients.json") for p in (folder, review))
    subjects = set(subject_ids_for(DS1))
    check(set(old) == set(new) == subjects, "Unexpected DS1 population")
    totals = {"original": {}, "lower": {}, "v_cost": {}}
    with (np.load(folder / "scores.npz", allow_pickle=False) as a,
          np.load(review / "scores.npz", allow_pickle=False) as b):
        for s in sorted(subjects):
            key = old[s]["record"]
            check(key in DS1 and subject_ids_for([key])[0] == s and key == new[s]["record"]
                  and old[s]["training"] == new[s]["training"] == sorted(subjects - {s}),
                  "Invalid DS1 membership")
            ann = wfdb.read_annotations(str(DEFAULT_ROOT / key), annotator="atr")
            refs = [(int(t), LABEL_OF.get(AAMI_MAP[c], -2))
                    for t, c in zip(ann.sample, ann.symbol, strict=True) if c in AAMI_MAP]
            support = np.bincount([v for _, v in refs if v >= 0], minlength=4)
            check(support.tolist() == new[s]["support"], "Wrong ECG support")
            for data, choices, suffix, patients, gate in (
                    (a, [("past", "original")], "_past", old, "reference"),
                    (b, [("argmax", "lower"), ("v_cost", "v_cost")], "_proba", new, "lower_gate")):
                y = match_labels(data[key + "_anchor"], refs)
                check(len(y) == old[s]["detectors"][gate]["candidates"]
                      and np.array_equal(y, data[key + "_label"]), "Unmatched candidate labels")
                for arm, name in choices:
                    scores = classification_metrics(y, data[key + suffix], support, end_to_end=True,
                                                    weights=[1, 1, 2, 1] if arm == "v_cost" else None)
                    check(scores == patients[s][arm]["pipeline"], "Wrong ECG pipeline metrics")
                    totals[name][s] = scores["matrix"]
    return totals


def analyse(eeg, delays, ecg, draws=DRAWS):
    """Use one matched count design per modality, including all secondary outcomes."""
    report, tests, local = {}, {}, {}
    streams = np.random.SeedSequence(42).spawn(2)
    for name, inputs, contrasts, metrics, primary, stream in (
            ("eeg", eeg, EEG, eeg_metrics, ("sensitivity", "false_per_h"), streams[0]),
            ("ecg", ecg, ECG, ecg_metrics, ("macro_nsvf", "V_recall"), streams[1])):
        design = PatientDesign.create(next(iter(inputs.values())), draws, np.random.default_rng(stream))
        out = {"subjects": len(design.subjects), "contrasts": {}}
        report[name] = out
        local[name] = {"subjects": design.subjects, "counts": inputs}
        tables = {arm: design.combine(rows) for arm, rows in inputs.items()}
        if name == "ecg":
            support = tables["lower"].sum(axis=2)[:, :4]
            check(all(np.array_equal(cm.sum(axis=2)[:, :4], support) for cm in tables.values()),
                  "Unaligned true support")
            # V weighting can move decisions to V only. It cannot change
            # missed references or the number of unmatched candidates.
            lower, weighted = tables["lower"], tables["v_cost"]
            check(np.all(weighted[:, 2, 2] >= lower[:, 2, 2]), "V recall fell under weighting")
            check(np.array_equal(lower[:, :, 4], weighted[:, :, 4])
                  and np.array_equal(lower[:, 4].sum(axis=1), weighted[:, 4].sum(axis=1))
                  and np.all(weighted[:, :, [0, 1, 3]] <= lower[:, :, [0, 1, 3]]),
                  "Unexpected decision changes outside V weighting")
            out["support"] = {
                c: {"patients": int((support[1:len(design.subjects)+1, i] > 0).sum()),
                    "references": int(support[0, i]),
                    "absent_draws": int((support[design.draws, i] == 0).sum())}
                for i, c in enumerate(CLASSES)}
        else:
            exposure = tables["tree_fixed"][:, [0, 3]]
            check(all(np.array_equal(rows[:, [0, 3]], exposure) for rows in tables.values()),
                  "Unequal exposure or events")
            for arm, rows in inputs.items():
                check(set(delays[arm]) == set(rows), "Delay subject mismatch")
                for subject, row in rows.items():
                    latencies = delays[arm][subject]
                    check(len(latencies) == row[0] and
                          sum(v is not None for v in latencies.values()) == row[1],
                          "Delay support disagrees with event counts")
            out["events"], out["seconds"] = map(int, exposure[0])
        estimates = {arm: metrics(rows) for arm, rows in tables.items()}
        for old, new in contrasts:
            key = new + "_minus_" + old
            result = {}
            out["contrasts"][key] = result
            for metric, before in estimates[old].items():
                row = design.compare(before, estimates[new][metric],
                                     family_size=8 if metric in primary else None,
                                     exchangeable=(name, key, metric) != RESERVED)
                result[metric] = row
                if metric in primary:
                    tests[(name, key, metric)] = row
            if name == "eeg":
                result["common_delay_s"] = common_delay(design, delays[old], delays[new])
    check(len(tests) == 8, "Incomplete family")
    # Reserve the original eighth slot without allowing a mechanically
    # directional comparison to advance the Holm step-down procedure.
    adjusted = holm({key: 1. if key == RESERVED else value["sign_flip_p"]
                     for key, value in tests.items()})
    for key, row in tests.items():
        row["holm_p"] = None if key == RESERVED else adjusted[key]
        row["interpretation"] = "Exploratory. Sign symmetry and independence are assumptions."
    # Keep the frozen family intact. Positive weight changes on unchanged
    # probabilities can add V decisions but cannot remove a V decision.
    monotone = tests[RESERVED]
    check(not monotone["negative"], "V recall fell under a pure V weight increase")
    monotone["interpretation"] = (
        "Descriptive only. V recall cannot fall when only its weight increases. "
        "Both p-values are withheld. Holm retains this slot with input one.")
    return report, local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "review", "pilot", "quality", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if (ROOT / "outputs/part6").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part6")
    start = perf_counter()
    plan = (ROOT / "docs/STATISTICAL_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(plan).hexdigest() == PLAN, "Statistical plan changed")
    published = read(ROOT / "docs/generalization_review_summary.json")
    original = read(ROOT / "docs/generalization_summary.json")
    index = load_index(args.quality, published["eeg"]["quality_sha256"],
                       read(args.pilot / "plan.json"))
    primary = args.run / "primary"
    check(fingerprint(primary, [p.name for p in primary.iterdir()]) == published["eeg"]["archive_sha256"],
          "Unexpected Part 5 EEG archive")
    check(hashlib.sha256((args.run / "ecg/patients.json").read_bytes()).hexdigest()
          == published["ecg"]["patient_archive_sha256"], "Unexpected Part 5 ECG archive")
    eeg, delays = eeg_inputs(primary, args.review / "eeg", index)
    ecg = ecg_inputs(args.run / "ecg", args.review / "ecg")
    for arm, group in (("original", original["ecg"]["past"]), ("lower", published["ecg"]["argmax"]),
                       ("v_cost", published["ecg"]["v_cost"])):
        check(np.array_equal(np.sum(list(ecg[arm].values()), axis=0), group["pipeline"]["matrix"]),
              "ECG aggregate disagrees with Part 5")
    for arm, group in (("tree_fixed", original["eeg"]["arms"]["tree"]["fixed"]),
                       ("tree_adaptive", published["eeg"]["tree"]["adaptive"]),
                       ("logistic_adaptive", published["eeg"]["reference"]["adaptive"])):
        r = group["pooled"]
        check(np.allclose(np.sum(list(eeg[arm].values()), axis=0),
                          [r["events"], r["detected"], r["false"], r["hours"]*3600, r["warning_s"]],
                          rtol=0, atol=1e-8), "EEG aggregate disagrees with Part 5")
    report, local = analyse(eeg, delays, ecg)
    report.update(protocol_sha256=PLAN, draws=DRAWS, seed=42, family_size=8, alpha=.05,
                  tested_endpoints=7, reserved_holm_input=1.,
                  provenance={
                      "primary_eeg": published["eeg"]["archive_sha256"],
                      "review_eeg": fingerprint(args.review / "eeg", ["reference.json", "tree.json"]),
                      "original_ecg": fingerprint(args.run / "ecg", ["patients.json", "scores.npz"]),
                      "review_ecg": fingerprint(args.review / "ecg", ["patients.json", "scores.npz"])},
                  scope="Exploratory paired analysis conditional on Part 5 development predictions",
                  git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                  versions={"python": platform.python_version(),
                            **{k: version(k) for k in ("numpy", "scipy", "scikit-learn", "wfdb")}},
                  elapsed_s=perf_counter()-start)
    args.output.mkdir(parents=True)
    for key, value in (("patients", local), ("summary", report)):
        with (args.output / (key + ".json")).open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
