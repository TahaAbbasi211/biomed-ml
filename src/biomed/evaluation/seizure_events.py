"""Offline event scoring on complete, non-overlapping CHB-MIT windows.

Times are integer samples on the original clock. Each call resets detector
state. No event annotations or training labels enter alarm generation.
"""
from numbers import Integral

import numpy as np

from ..datasets.chbmit_quality import FS, WIDTH


def warnings_from_scores(scores, threshold):
    """Emit once per run at the second high window end. Clear at first low end."""
    p = np.asarray(scores, dtype=float)
    if (p.ndim != 1 or not p.size or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1)) or not 0 <= threshold <= 1):
        raise ValueError("Expected finite window scores and threshold in [0, 1]")
    high = p >= threshold
    # True runs [i, j) measured in windows. A low observation takes effect
    # only at its end. At the coverage cutoff there is no time left to warn.
    edges = np.flatnonzero(np.diff(np.r_[False, high, False]))
    return [(int(i + 2) * WIDTH, int(min(j + 1, len(p))) * WIDTH)
            for i, j in edges.reshape(-1, 2) if j - i >= 2 and i + 2 < len(p)]


def score_record(scores, threshold, events):
    """Match notification onsets once to sorted, disjoint [start, end) events.

    An existing warning does not renew at seizure onset. Duplicate onsets
    during the same seizure are counted separately from false alarms.
    Reject censored events rather than silently dropping affected exposure.
    """
    warnings = warnings_from_scores(scores, threshold)
    stop = len(scores) * WIDTH
    matches = []
    previous_end = 0
    for start, end in events:
        if (not all(isinstance(t, Integral) and not isinstance(t, bool) for t in (start, end))
                or not previous_end <= start < end <= stop):
            raise ValueError("Events must be ordered, disjoint and within scored samples")
        matches.append({"start": int(start), "end": int(end), "latency_s": None})
        previous_end = end

    alarms = []
    i = 0
    for onset, clear in warnings:
        while i < len(matches) and matches[i]["end"] <= onset:
            i += 1
        event = None
        kind = "false"
        if i < len(matches) and matches[i]["start"] <= onset:
            event = i
            kind = "duplicate"
            if matches[i]["latency_s"] is None:
                matches[i]["latency_s"] = (onset - matches[i]["start"]) / FS
                kind = "detection"
        alarms.append({"onset": onset, "clear": clear, "event_index": event, "kind": kind})
    return {"samples": stop, "events": matches, "alarms": alarms}


def _ratio(a, b):
    return a / b if b else None


def _metrics(events, detected, false, hours, warning_hours, delays):
    return {
        "sensitivity": _ratio(detected, events),
        "false_per_h": _ratio(false, hours),
        "false_per_24h": _ratio(24 * false, hours),
        "time_in_warning": _ratio(warning_hours, hours),
        "mean_latency_s": float(np.mean(delays)) if delays else None,
        "median_latency_s": float(np.median(delays)) if delays else None,
    }


def summarize(records):
    """Pool additive counts and scored exposure, preserving all missed seizures."""
    records = list(records)
    events = [e for r in records for e in r["events"]]
    alarms = [a for r in records for a in r["alarms"]]
    delays = [e["latency_s"] for e in events if e["latency_s"] is not None]
    false = sum(a["kind"] == "false" for a in alarms)
    duplicates = sum(a["kind"] == "duplicate" for a in alarms)
    hours = sum(r["samples"] for r in records) / (FS * 3600)
    warning_s = sum(a["clear"] - a["onset"] for a in alarms) / FS
    if len(alarms) != len(delays) + duplicates + false:
        raise ValueError("Alarm and detection counts do not reconcile")
    return {
        "records": len(records), "hours": hours, "warning_s": warning_s,
        "events": len(events), "detected": len(delays), "missed": len(events) - len(delays),
        "alarms": len(alarms), "duplicates": duplicates, "false": false,
        **_metrics(len(events), len(delays), false, hours, warning_s / 3600, delays),
    }


METRICS = ("sensitivity", "false_per_h", "false_per_24h", "time_in_warning",
           "mean_latency_s", "median_latency_s")


def patient_means(summaries):
    """Weight each eligible person equally. Exclude only undefined ratios."""
    result = {}
    for key in METRICS:
        values = [r[key] for r in summaries if r[key] is not None]
        result[key] = sum(values) / len(values) if values else None
    return result


def paired_patient_differences(pairs, draws, seed):
    """Bootstrap equal-patient changes on identical exposure, nested minus fixed.

    Delay is conditional on detection, so it has no common comparison set here.
    """
    rng = np.random.default_rng(seed)
    if len(pairs) < 2 or draws < 1:
        raise ValueError("Need at least two paired subjects and positive draw count")
    indices = rng.integers(len(pairs), size=(draws, len(pairs)))
    result = {"seed": seed, "draws": draws, "subjects": len(pairs)}
    for key in ("sensitivity", "false_per_h", "time_in_warning"):
        delta = np.array([nested[key] - fixed[key] if fixed[key] is not None
                          and nested[key] is not None else np.nan
                          for fixed, nested in pairs])
        sampled = delta[indices]
        valid = np.isfinite(sampled).any(axis=1)
        means = np.nanmean(sampled[valid], axis=1)
        result[key] = {
            "mean_change": float(np.nanmean(delta)) if np.isfinite(delta).any() else None,
            "eligible_subjects": int(np.isfinite(delta).sum()),
            "valid": len(means),
            "percentile_95": np.percentile(means, [2.5, 97.5]).tolist() if len(means) else None,
        }
    return result


def patient_statistics(by_subject, draws=2000, seed=42):
    """Resample subjects with replacement, including all of their records.

    Both estimands condition on the original OOF predictions. Equal-patient
    latency statistics average the corresponding within-patient statistic.
    Intervals omit undefined replicates and disclose the valid counts.
    """
    if len(by_subject) < 2 or draws < 1:
        raise ValueError("Need at least two subjects and positive bootstrap draws")
    clusters = [list(by_subject[s]) for s in sorted(by_subject)]
    if not all(clusters):
        raise ValueError("Each subject needs at least one scored record")
    patients = [summarize(c) for c in clusters]
    records = [r for c in clusters for r in c]
    result = {
        "pooled": summarize(records),
        "event_free_files": summarize(r for r in records if not r["events"]),
        "patient_mean": patient_means(patients),
        "eligible_subjects": {k: sum(p[k] is not None for p in patients) for k in METRICS},
    }
    samples = {name: {k: [] for k in METRICS} for name in ("pooled", "patient_mean")}
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        indices = rng.integers(len(clusters), size=len(clusters))
        pooled = summarize(r for i in indices for r in clusters[i])
        mean = patient_means([patients[i] for i in indices])
        for name, row in (("pooled", pooled), ("patient_mean", mean)):
            for key, values in samples[name].items():
                if row[key] is not None:
                    values.append(row[key])
    result["patient_bootstrap"] = {
        "seed": seed, "draws": draws,
        **{name: {k: {"valid": len(v), "percentile_95": (
            np.percentile(v, [2.5, 97.5]).tolist() if v else None)}
                  for k, v in group.items()} for name, group in samples.items()},
    }
    return result
