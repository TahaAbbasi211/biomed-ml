"""Descriptive, post-hoc replay of frozen held-out CHB-MIT predictions.

No estimator is fitted here. Never use review results for threshold selection.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..datasets.chbmit_artifacts import checked_flags, load_index
from ..datasets.chbmit_quality import FS, RULES, WIDTH
from .chbmit_events import BUDGET, FIXED, GRID, choose_threshold
from .seizure_events import summarize


def archive_digest(directory):
    """Fingerprint the local decision audit and score shards in stable filename order."""
    directory = Path(directory)
    digest = hashlib.sha256()
    for path in [directory / "folds.json", *sorted(directory.glob("*.oof.npz"))]:
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def replay(scores, events, threshold, consecutive):
    """Independent sequential reference for full, uncensored record grids."""
    if consecutive not in (1, 2, 3):
        raise ValueError("Expected one, two or three consecutive observations")
    stop = len(scores) * WIDTH
    matches = [{"start": a, "end": b, "latency_s": None} for a, b in events]
    alarms = []
    run = 0
    for i, p in enumerate(scores, 1):
        t = i * WIDTH
        run = run + 1 if p >= threshold else 0
        if not run and alarms and alarms[-1]["clear"] == stop:
            alarms[-1]["clear"] = t
        if run != consecutive or t == stop:
            continue
        index = next((j for j, (a, b) in enumerate(events) if a <= t < b), None)
        kind = "false"
        if index is not None:
            match = matches[index]
            kind = "duplicate"
            if match["latency_s"] is None:
                match["latency_s"] = (t - match["start"]) / FS
                kind = "detection"
        alarms.append(dict(onset=t, clear=stop, event_index=index, kind=kind))
    return dict(samples=stop, events=matches, alarms=alarms)


def diagnose(scores, flags, threshold, result):
    """Describe missed opportunities and false notifications on the original timeline.

    Compare all nonictal decision timestamps with two windows of history.
    The denominator includes low scores and ongoing warnings. These overlapping
    opportunities describe frequency, not independent trials or monitored hours.
    """
    n = len(scores)
    bits = np.bitwise_or.reduce(flags, axis=1)
    ends = np.arange(1, n + 1) * WIDTH
    eligible = (ends >= 2 * WIDTH) & (ends < n * WIDTH)
    background = eligible.copy()
    misses = []
    for event in result["events"]:
        a, b = event["start"], event["end"]
        inside = (a <= ends) & (ends < b)
        background &= ~inside
        if event["latency_s"] is not None:
            continue
        possible = inside & eligible
        prior = next((w for w in result["alarms"] if w["onset"] < a < w["clear"]), None)
        peak = float(scores[possible].max()) if possible.any() else None
        if prior is not None:
            reason = "warning_active_at_onset"
        elif peak is None:
            reason = "no_eligible_end"
        elif peak < threshold:
            reason = "below_threshold"
        else:
            reason = "high_without_new_trigger"
        overlap = (ends > a) & (ends - WIDTH < b)
        misses.append(dict(start=a, end=b, reason=reason, peak=peak,
                           prior_warning_lead_s=(a - prior["onset"]) / FS if prior else None,
                           high_ends=int(np.count_nonzero(scores[possible] >= threshold)),
                           eligible_ends=int(possible.sum()),
                           flagged_overlapping_windows=int(np.count_nonzero(bits[overlap])),
                           overlapping_windows=int(overlap.sum())))

    pairs = bits.copy()
    pairs[1:] |= bits[:-1]
    counts = Counter(flagged=int(np.count_nonzero(pairs[background])),
                     clear=int(np.count_nonzero(pairs[background] == 0)))
    alarms = []
    for alarm in result["alarms"]:
        if alarm["kind"] != "false":
            continue
        t = alarm["onset"]
        i = t // WIDTH - 1
        if not background[i]:
            raise ValueError("False onset outside background grid")
        names = [name for name, cfg in RULES.items() if pairs[i] & cfg["bit"]]
        near = any(e["start"] - 60 * FS <= t < e["end"] + 60 * FS
                   for e in result["events"])
        alarms.append({"onset": t, "flags": names, "near_event": near})
        counts["false_flagged" if names else "false_clear"] += 1
    return {"opportunities": dict(counts), "misses": misses, "false_alarms": alarms}


def _summarize_reviews(details):
    counts = Counter()
    misses = Counter()
    types = Counter()
    near = 0
    for detail in details:
        counts.update(detail["opportunities"])
        misses.update(m["reason"] for m in detail["misses"])
        for alarm in detail["false_alarms"]:
            types.update(alarm["flags"])
            near += alarm["near_event"]
    return {
        "opportunities": {k: counts[k] for k in ("flagged", "clear", "false_flagged", "false_clear")},
        "false_by_flag": {k: types[k] for k in RULES},
        "false_within_60s": near, "misses": dict(misses),
    }


def _validate_folds(folds, index):
    subjects = {row["subject"] for row in index.values()}
    if sorted(f["test"] for f in folds) != sorted(subjects):
        raise ValueError("Missing or repeated outer patients")
    for f in folds:
        train = subjects - {f["test"]}
        selection = f["selection"]
        inner = selection["inner"]
        if (sorted(f["train"]) != sorted(train)
                or sorted(i["test"] for i in inner) != sorted(train)
                or any(sorted(i["train"]) != sorted(train - {i["test"]}) for i in inner)):
            raise ValueError("Invalid nested patient split")
        candidates = selection["candidates"]
        chosen = choose_threshold(candidates)
        if ([r["threshold"] for r in candidates] != list(GRID)
                or selection["threshold"] != chosen["threshold"]
                or selection["budget_met"] != (chosen["false_per_h"] <= BUDGET)):
            raise ValueError("Invalid inner operating point")
        keys = {key for key, row in index.items() if row["subject"] == f["test"]}
        for policy, threshold in (("fixed", FIXED), ("nested", chosen["threshold"])):
            data = f["policies"][policy]
            if set(data["records"]) != keys or data["threshold"] != threshold:
                raise ValueError("Wrong held-out records or decision threshold")


def _scores(directory, row):
    with np.load(directory / (Path(row["record"]).name + ".oof.npz"), allow_pickle=False) as data:
        p = data["score"]
        n = row["file_samples"] // WIDTH
        if (data["record"].item() != row["record"] or data["subject"].item() != row["subject"]
                or p.shape != (n,) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
                or not np.array_equal(data["start_sample"], np.arange(n) * WIDTH)):
            raise ValueError("Invalid held-out score grid")
    return p


def review(directory, quality, plan, quality_sha256, archive_sha256):
    """Bind the QC and OOF archives, replay both policies and separate local details."""
    directory = Path(directory)
    if archive_digest(directory) != archive_sha256:
        raise ValueError("OOF archive digest mismatch")
    index = load_index(quality, quality_sha256, plan)
    summary = json.loads((directory / "summary.json").read_bytes())
    if (summary["coverage"]["quality_sha256"] != quality_sha256
            or summary["protocol"] != "chbmit-offline-events-v1"
            or len(list(directory.glob("*.oof.npz"))) != len(index)):
        raise ValueError("Incompatible event run")
    folds = json.loads((directory / "folds.json").read_bytes())
    _validate_folds(folds, index)
    aggregate = {"protocol": "chbmit-offline-error-review-v1",
                 "quality_sha256": quality_sha256, "archive_sha256": archive_sha256}
    local = {}
    for policy in ("fixed", "nested"):
        timelines = {k: [] for k in (1, 2, 3)}
        patients = {}
        all_details = []
        for f in folds:
            data = f["policies"][policy]
            details = {}
            for key, original in data["records"].items():
                row = index[key]
                flags, _, _ = checked_flags(quality, row)
                scores = _scores(directory, row)
                for k, records in timelines.items():
                    records.append(replay(scores, row["events"], data["threshold"], k))
                if timelines[2][-1] != original:
                    raise ValueError("Reference timeline disagrees with primary policy")
                details[key] = diagnose(scores, flags, data["threshold"], original)
            if summarize(data["records"].values()) != data["summary"]:
                raise ValueError("Patient summary mismatch")
            patients[f["test"]] = {"records": details, **_summarize_reviews(details.values())}
            all_details.extend(details.values())

        primary = summarize(timelines[2])
        result = _summarize_reviews(all_details)
        c = result["opportunities"]
        if (primary != summary[policy]["pooled"] or sum(result["misses"].values()) != primary["missed"]
                or c["false_clear"] + c["false_flagged"] != primary["false"]):
            raise ValueError("Unreconciled primary counts")
        contrasts = []
        for patient in patients.values():
            counts = patient["opportunities"]
            if counts["flagged"] and counts["clear"]:
                contrasts.append(counts["false_flagged"] / counts["flagged"]
                                 - counts["false_clear"] / counts["clear"])
        result["patients_with_both"] = len(contrasts)
        result["higher_when_flagged"] = sum(x > 0 for x in contrasts)
        result["equal_rates"] = sum(x == 0 for x in contrasts)
        result["lower_when_flagged"] = sum(x < 0 for x in contrasts)
        result["patient_mean_excess_per_1000"] = (
            float(np.mean(contrasts) * 1000) if contrasts else None)
        result["timing"] = {str(k): summarize(records) for k, records in timelines.items()}
        aggregate[policy] = result
        local[policy] = patients
    return aggregate, local
