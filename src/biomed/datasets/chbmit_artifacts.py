"""Descriptive CHB-MIT artifact review. Never use review flags to select test rows."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.signal import periodogram

from .chbmit import CHBMITDataset, COMMON_18_CHANNELS, _split_fields, iter_edf_channels
from .chbmit_manifest import inspect_edf
from .chbmit_pilot import frozen_plan_json
from .chbmit_quality import FS, RULES, WIDTH, window_grid

# Exploratory intervals selected from the first QC review, in record-relative seconds.
INTERVALS = {
    "chb02/chb02_16+.edf": (0, 2648, "step"),
    "chb08/chb08_05.edf": (3424, 3600, "rail"),
    "chb03/chb03_01.edf": (804, 820, "flat"),
    "chb19/chb19_28.edf": (336, 352, "flat"),
}


def load_index(directory, expected_digest, plan):
    """Bind the QC report to its independently retained digest and the pilot identities."""
    raw = (Path(directory) / "quality.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("Quality report digest mismatch")
    report = json.loads(raw)
    if (report["schema"] != "chbmit-qc-v1" or report["protocol"] != plan["protocol"]
            or report["rules"] != RULES or report["channels"] != list(COMMON_18_CHANNELS)
            or report["fs"] != FS or report["window_samples"] != WIDTH):
        raise ValueError("Unexpected quality report configuration")
    rows = {r["record"]: r for r in report["records"]}
    pinned = json.loads(frozen_plan_json(plan))["records"]
    if len(rows) != len(report["records"]) or set(rows) != {r["record"] for r in pinned}:
        raise ValueError("Quality cohort is incomplete or duplicated")
    for item in pinned:
        row = rows[item["record"]]
        events = [[a * FS, b * FS] for a, b in item["intervals_s"]]
        if row["subject"] != item["subject"] or row["events"] != events:
            raise ValueError("Subject or event mismatch")
    return rows


def checked_flags(directory, row):
    """Recover verified row alignment, including guard windows and exact ictal samples."""
    path = Path(directory) / (Path(row["record"]).name + ".quality.npz")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["quality_sha256"]:
        raise ValueError("Quality archive digest mismatch")
    starts, ends, overlap = window_grid(row["file_samples"], row["events"])
    intervals = [(a / FS, b / FS) for a, b in row["events"]]
    labels = CHBMITDataset(use_cache=False).window_labels(len(starts), intervals)
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        flags = data["flags"]
        if (data["record"].item() != row["record"] or data["subject"].item() != row["subject"]
                or not np.array_equal(data["start_sample"], starts)
                or not np.array_equal(data["end_sample"], ends)
                or not np.array_equal(data["case_start_sample"], starts + row["case_offset_samples"])
                or not np.array_equal(data["ictal_samples"], overlap)
                or not np.array_equal(data["labels"], labels)
                or flags.shape != (len(starts), len(COMMON_18_CHANNELS))
                or flags.dtype != np.uint8 or np.any(flags > 31)):
            raise ValueError("Quality archive alignment failure")
    return flags, labels, overlap


def exclusion_impact(mask, labels, overlap, events):
    """Count support lost if flagged windows vanished. This does not score a detector."""
    starts = np.arange(len(mask)) * WIDTH
    touched = complete = 0
    for a, b in events:
        intersection = np.maximum(0, np.minimum(b, starts + WIDTH) - np.maximum(a, starts))
        lost = int(intersection[mask].sum())
        touched += int(lost > 0)
        complete += int(lost == b - a)
    return {
        "windows": int(mask.sum()), "ictal_rows": int((mask & (labels == 1)).sum()),
        "background_rows": int((mask & (labels == 0)).sum()),
        "guard_rows": int((mask & (labels == -1)).sum()),
        "ictal_samples": int(overlap[mask].sum()),
        "events_touched": touched, "events_fully_covered_by_flags": complete,
    }


def spectral_profile(samples, low, high):
    """Summarize one channel using separate 4 s spectra without joining discontinuities."""
    windows = np.asarray(samples, dtype=np.float64)
    if (windows.ndim != 2 or windows.shape[1] != WIDTH or not len(windows)
            or not np.isfinite(windows).all() or not low < high):
        raise ValueError("Expected finite, complete 4 s windows and ordered physical limits")
    freqs, psd = periodogram(windows, FS, window="hann", detrend="constant", scaling="density")
    band = (freqs >= 1) & (freqs <= 100)
    total = psd[:, band].sum(axis=1)
    valid = total > 0
    median_psd = np.median(psd[:, band], axis=0)

    def fraction(lo, hi):
        if not valid.any():
            return None
        power = psd[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1)
        return float(np.median(power[valid] / total[valid]))

    stats = {
        "windows": len(windows), "zero_band_power": int((~valid).sum()),
        "median_span_uv": float(np.median(np.ptp(windows, axis=1))),
        "rail_sample_fraction": float(np.mean((windows <= low + .001) | (windows >= high - .001))),
        "constant_pair_fraction": float(np.mean(np.diff(windows, axis=1) == 0)),
        "step_pair_fraction": float(np.mean(np.abs(np.diff(windows, axis=1)) >= 200)),
        "median_59_61_fraction": fraction(59, 61),
        "median_40_100_fraction": fraction(40, 100),
        "peak_hz": float(freqs[band][median_psd.argmax()]) if median_psd.max() > 0 else None,
    }
    return stats, freqs[band], median_psd


def comparison_masks(labels, start_s, stop_s):
    """Compare a whole target interval with all other background windows in that file."""
    if not 0 <= start_s < stop_s <= len(labels) * 4 or start_s % 4 or stop_s % 4:
        raise ValueError("Review interval must align with complete windows")
    times = np.arange(len(labels)) * 4
    target = (times >= start_s) & (times < stop_s)
    reference = ~target & (labels == 0)
    if not reference.any():
        raise ValueError("No within-record background comparator")
    return target, reference


def digital_audit(path, info, flags):
    """Distinguish exact EDF header endpoints from excursions in signed 16-bit data."""
    n = info["channels"]
    with path.open("rb") as stream:
        fixed = stream.read(256)
        header = stream.read(n * 256)
    limits = [_split_fields(header, n * pos, n, 8)[0] for pos in (120, 128)]
    sizes = [int(x) for x in _split_fields(header, n * 216, n, 8)[0]]
    offsets = np.cumsum([0, *sizes])
    raw = np.memmap(path, mode="r", dtype="<i2", offset=int(fixed[184:192]),
                    shape=(int(fixed[236:244]), sum(sizes)))
    counts = {"at_limit": 0, "outside": 0, "channel_samples": 0}
    for channel, index in enumerate(info["indices"]):
        x = raw[:, offsets[index]:offsets[index+1]].reshape(-1)
        low, high = (int(float(values[index])) for values in limits)
        exact = (x == low) | (x == high)
        outside = (x < low) | (x > high)
        counts["at_limit"] += int(exact.sum())
        counts["outside"] += int(outside.sum())
        counts["channel_samples"] += len(x)
        combined = (exact | outside)[:len(flags) * WIDTH].reshape(-1, WIDTH).any(axis=1)
        if not np.array_equal(combined, (flags[:, channel] & RULES["rail"]["bit"]) != 0):
            raise ValueError("EDF digital limits disagree with the physical range screen")
    return counts


def review_record(path, info, row, interval, flags, labels):
    """Compare all 18 raw derivations and return one deterministic local illustration."""
    start, stop, rule = interval
    masks = comparison_masks(labels, start, stop)
    with path.open("rb") as stream:
        n = info["channels"]
        stream.seek(256)
        header = stream.read(n * 256)
    low, _ = _split_fields(header, n * 104, n, 8)
    high, _ = _split_fields(header, n * 112, n, 8)
    hits = (flags[masks[0]] & RULES[rule]["bit"]) != 0
    selected = int(hits.sum(axis=0).argmax())
    channels = {}
    illustration = {}
    for i, (signal, fs, name) in enumerate(iter_edf_channels(path, COMMON_18_CHANNELS)):
        if fs != FS or name != COMMON_18_CHANNELS[i] or len(signal) != row["file_samples"]:
            raise ValueError("Unexpected sampling or montage")
        windows = signal[:len(labels) * WIDTH].reshape(-1, WIDTH)
        idx = info["indices"][i]
        channels[name] = {}
        for group, mask in zip(("target", "reference"), masks):
            stats, freqs, power = spectral_profile(windows[mask], float(low[idx]), float(high[idx]))
            channels[name][group] = stats
            if i == selected:
                indices = np.flatnonzero(mask)
                middle = int(indices[len(indices) // 2])
                illustration[group] = (middle * 4, windows[middle].copy(), freqs, power)
    return {
        "record": row["record"], "interval_s": [start, stop], "rule": rule,
        "min_channels_flagged": int(hits.sum(axis=1).min()),
        "illustrated_channel": COMMON_18_CHANNELS[selected], "channels": channels,
    }, illustration


def review_artifacts(directory, digest, plan, root, background):
    """Review raw intervals and quantify label-dependent loss without changing data."""
    rows = load_index(directory, digest, plan)
    expected = {r["record"]: r["sha256"] for r in plan["records"]}
    totals, subjects, details, illustrations = {}, {}, [], []
    channels = np.zeros((len(COMMON_18_CHANNELS), len(RULES)), dtype=np.int64)
    digital = {}
    for record, row in rows.items():
        flags, labels, overlap = checked_flags(directory, row)
        path = Path(root if row["events"] else background) / record
        _, info = inspect_edf(path)
        if info["sha256"] != expected[record] or info["duration_s"] * FS != row["file_samples"]:
            raise ValueError("Recording integrity failure")
        digital[record] = digital_audit(path, info, flags)
        masks = {"any": flags.any(axis=1)}
        for j, (name, rule) in enumerate(RULES.items()):
            hit = (flags & rule["bit"]) != 0
            masks[name] = hit.any(axis=1)
            channels[:, j] += hit.sum(axis=0)
        masks["all_windows"] = np.ones(len(labels), dtype=bool)
        subject = subjects.setdefault(row["subject"], {})
        for name, mask in masks.items():
            lost = exclusion_impact(mask, labels, overlap, row["events"])
            for group in (totals, subject):
                counts = group.setdefault(name, {})
                for k, value in lost.items():
                    counts[k] = counts.get(k, 0) + value
        if record in INTERVALS:
            entry, plot = review_record(path, info, row, INTERVALS[record], flags, labels)
            details.append(entry)
            illustrations.append(plot)
    if len(details) != len(INTERVALS):
        raise ValueError("Missing prespecified review interval")
    return {
        "schema": "chbmit-artifacts-v1", "quality_sha256": digest,
        "policy": "retain_all_complete_windows", "records": len(rows),
        "flagged_support": totals, "subject_support": subjects,
        "digital_samples": digital,
        "channel_windows": {c: dict(zip(RULES, counts)) for c, counts in
                            zip(COMMON_18_CHANNELS, channels.tolist())},
        "comparisons": details,
    }, illustrations
