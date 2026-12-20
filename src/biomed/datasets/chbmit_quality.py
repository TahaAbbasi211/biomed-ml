"""Offline CHB-MIT pilot quality and annotation checks. No training or alarm scoring."""
import hashlib
import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import wfdb

from ..features.eeg_multichannel import MultiChannelEEGFeatures
from .chbmit import (
    CHBMITDataset, COMMON_18_CHANNELS, _split_fields, iter_edf_channels, summary_blocks,
)
from .chbmit_manifest import _metadata, _release, inspect_edf
from .chbmit_pilot import BASE_URL, frozen_plan_json

FS = 256
WIDTH = FS * 4
REVIEW_ONLY = ("chb07/chb07_19.edf", "chb09/chb09_08.edf")


def fetch_sidecars(plan, root, metadata, destination):
    """Fetch only pinned WFDB annotations for this pilot and two disputed summaries."""
    records = json.loads(frozen_plan_json(plan))["records"]
    hashes, _, _, _ = _release(Path(root), Path(metadata))
    selected = [r["record"] for r in records if r["annotation"] == "seizure"]
    for record in [*selected, *REVIEW_ONLY]:
        key = record + ".seizures"
        expected = hashes[key]
        path = Path(destination) / key
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Existing annotation checksum mismatch for {record}")
            continue
        with urllib.request.urlopen(BASE_URL + key, timeout=30) as response:
            payload = response.read(65537)
        if len(payload) > 65536 or hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Invalid annotation download for {record}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
        print(f"Verified {key}", flush=True)


# Engineering review prompts only. Values are in microvolts unless otherwise noted.
RULES = {
    "flat": {"bit": 1, "identical_samples": 256},
    "rail": {"bit": 2, "tolerance_uv": 0.001},
    "range": {"bit": 4, "peak_to_peak_uv": 1000},
    "step": {"bit": 8, "adjacent_uv": 200},
    "line": {"bit": 16, "fraction": 0.5, "min_std_uv": 10},
}


def read_events(path, expected_sha256, limit=None):
    """Read paired WFDB markers. Endpoints are exclusive 256 Hz sample offsets."""
    path = Path(path)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"Missing or altered annotation: {path.name}")
    ann = wfdb.read_annotations(path)
    samples = np.asarray(ann.sample)
    if (samples.ndim != 1 or samples.dtype.kind not in "iu" or not len(samples)
            or len(samples) % 2 or list(ann.symbol) != ["[", "]"] * (len(samples) // 2)):
        raise ValueError(f"Invalid event markers: {path.name}")
    pairs = samples.reshape(-1, 2)
    if (samples[0] < 0 or np.any(pairs[:, 0] >= pairs[:, 1])
            or np.any(pairs[1:, 0] < pairs[:-1, 1])
            or (limit is not None and samples[-1] > limit)):
        raise ValueError(f"Invalid event bounds: {path.name}")
    return pairs.tolist()


def verified_events(row, directory, hashes, limit):
    """Require exact agreement with the pinned plan. Absence alone never proves zero."""
    key = row["record"] + ".seizures"
    path = Path(directory) / key
    if row["annotation"] == "zero_declared" and row["intervals_s"] == []:
        if key in hashes or path.exists():
            raise ValueError(f"Unexpected sidecar: {key}")
        return []
    if row["annotation"] != "seizure" or not row["intervals_s"] or key not in hashes:
        raise ValueError(f"Unresolved annotations: {key}")
    pairs = read_events(path, hashes[key], limit)
    if pairs != [[a * FS, b * FS] for a, b in row["intervals_s"]]:
        raise ValueError(f"Summary and WFDB times disagree: {key}")
    return pairs


def channel_quality(signal, low, high):
    """Screen raw 256 Hz microvolt samples without seeing labels or other patients."""
    signal = np.asarray(signal)
    if (signal.ndim != 1 or signal.size < WIDTH or not np.isfinite(signal).all()
            or not np.isfinite([low, high]).all() or low >= high):
        raise ValueError("Invalid signal or physical limits")
    count = signal.size // WIDTH
    windows = signal[:count * WIDTH].reshape(count, WIDTH)
    flags = np.zeros(count, dtype=np.uint8)
    # Detect a constant run across a window boundary, marking both intersected rows.
    edges = np.r_[0, np.flatnonzero(signal[1:] != signal[:-1]) + 1, len(signal)]
    for i in np.flatnonzero(np.diff(edges) >= RULES["flat"]["identical_samples"]):
        flags[edges[i] // WIDTH:(edges[i + 1] - 1) // WIDTH + 1] |= RULES["flat"]["bit"]

    minimum = windows.min(axis=1)
    maximum = windows.max(axis=1)
    tolerance = RULES["rail"]["tolerance_uv"]
    flags[(minimum <= low + tolerance) | (maximum >= high - tolerance)] |= RULES["rail"]["bit"]
    span = maximum - minimum
    flags[span >= RULES["range"]["peak_to_peak_uv"]] |= RULES["range"]["bit"]
    # Attribute a cross-window jump to the window containing the later sample.
    jumps = np.abs(np.diff(windows.ravel(), prepend=signal[0])).reshape(count, WIDTH).max(axis=1)
    flags[jumps >= RULES["step"]["adjacent_uv"]] |= RULES["step"]["bit"]

    freq = np.fft.rfftfreq(WIDTH, 1 / FS)
    taper = np.hanning(WIDTH)
    fraction = np.zeros(count)
    for i in range(0, count, 64):
        block = windows[i:i + 64].astype(np.float64)
        block -= block.mean(axis=1, keepdims=True)
        power = np.abs(np.fft.rfft(block * taper)) ** 2
        total = power[:, (freq >= 1) & (freq <= 100)].sum(axis=1)
        line = power[:, (freq >= 59) & (freq <= 61)].sum(axis=1)
        np.divide(line, total, out=fraction[i:i + len(block)], where=total > 0)
    std = windows.std(axis=1, dtype=np.float64)
    line = RULES["line"]
    flags[(std >= line["min_std_uv"]) & (fraction >= line["fraction"])] |= line["bit"]
    return {
        "flags": flags, "span_uv": span, "max_step_uv": jumps,
        "std_uv": std.astype(np.float32), "line_fraction": fraction.astype(np.float32),
    }


def _quality_matrix(path, info):
    with path.open("rb") as stream:
        n = info["channels"]
        stream.seek(256)
        header = stream.read(n * 256)
    low, _ = _split_fields(header, n * 104, n, 8)
    high, _ = _split_fields(header, n * 112, n, 8)
    columns = []
    for (signal, fs, name), idx in zip(iter_edf_channels(path, COMMON_18_CHANNELS),
                                       info["indices"], strict=True):
        if fs != FS or signal.size != info["duration_s"] * FS or name != COMMON_18_CHANNELS[len(columns)]:
            raise ValueError(f"Unexpected channel layout: {path.name}")
        columns.append(channel_quality(signal, float(low[idx]), float(high[idx])))
    return {key: np.column_stack([c[key] for c in columns]) for key in columns[0]}


def window_grid(samples, events):
    """Return all complete windows and exact ictal overlap independent of guard labels."""
    starts = np.arange(samples // WIDTH, dtype=np.int64) * WIDTH
    ends = starts + WIDTH
    overlap = np.zeros(len(starts), dtype=np.int32)
    for a, b in events:
        overlap += np.maximum(0, np.minimum(ends, b) - np.maximum(starts, a)).astype(np.int32)
    return starts, ends, overlap


def load_verified_features(path, archive, row, starts):
    """Check immutable bytes, identities, feature shape and all labels before alignment."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != archive["shard_sha256"]:
        raise ValueError(f"Feature checksum mismatch: {path.name}")
    labels = CHBMITDataset(use_cache=False).window_labels(len(starts), row["intervals_s"])
    with np.load(io.BytesIO(data), allow_pickle=False) as shard:
        features = shard["features"]
        if (shard["record"].item() != row["record"] or shard["subject"].item() != row["subject"]
                or features.shape != (len(starts), len(MultiChannelEEGFeatures().feature_names))
                or not np.isfinite(features).all()
                or not np.array_equal(shard["start_sample_256hz"], starts)
                or not np.array_equal(shard["labels"], labels)):
            raise ValueError(f"Feature alignment failure: {path.name}")
    return features, labels


def verify_features(path, archive, row, starts):
    """Keep the original labels-only QC interface."""
    return load_verified_features(path, archive, row, starts)[1]


def _disputed(root, metadata, sidecars, hashes):
    findings = []
    for record in REVIEW_ONLY:
        case, name = record.split("/")
        key = f"{case}/{case}-summary.txt"
        text = _metadata(root, metadata, key, hashes[key])
        # Preserve event order, even when the summary's event numbers disagree.
        block = summary_blocks(text)[name]
        times = re.findall(r"Seizure(?:\s+\d+)?\s+(Start|End) Time:\s*(\d+)", block)
        key = record + ".seizures"
        pairs = read_events(sidecars / key, hashes[key])
        expected = [(kind, offset) for pair in pairs for kind, offset in zip(("Start", "End"), pair)]
        findings.append({
            "record": record, "sidecar_samples": pairs, "status": "quarantined",
            "times_agree_ignoring_numbering": [(kind, int(t) * FS) for kind, t in times] == expected,
        })
    return findings


def _chronology(files):
    """Sort within each case. Never fill gaps or join separate recording contexts."""
    origins = {}
    last = {}
    for case, start, row, path, info, archive in sorted(files, key=lambda x: (x[0], x[1])):
        offset = int((start - origins.setdefault(case, start)).total_seconds()) * FS
        gap = offset - last[case] if case in last else None
        if gap is not None and gap < 0:
            raise ValueError(f"Overlapping EDFs: {case}")
        expected = None if gap is None else gap / FS
        if archive["gap_s"] != expected:
            raise ValueError(f"Feature chronology mismatch: {case}")
        last[case] = offset + int(info["duration_s"] * FS)
        yield offset, gap, row, path, info, archive


def quality_report(plan, pilot, root, background, metadata, sidecars, output, summary_sha256):
    """Build a local time index and non-exclusionary raw EEG flags for the frozen pilot."""
    plan = json.loads(frozen_plan_json(plan))
    pilot, root, background, metadata, sidecars, output = map(
        Path, (pilot, root, background, metadata, sidecars, output)
    )
    if output.exists():
        raise FileExistsError("Use a new quality run directory")
    if json.loads((pilot / "plan.json").read_bytes()) != plan:
        raise ValueError("Pilot selection changed")
    raw = (pilot / "features/summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != summary_sha256:
        raise ValueError("Expected the independently recorded pilot summary digest")
    summary = json.loads(raw)
    if (summary["protocol"] != plan["protocol"] or summary["release"] != plan["release"]
            or summary["features"] != MultiChannelEEGFeatures().feature_names
            or summary["channel_order"] != list(COMMON_18_CHANNELS)):
        raise ValueError("Feature configuration mismatch")
    hashes, _, _, _ = _release(root, metadata)
    disputed = _disputed(root, metadata, sidecars, hashes)
    files = []
    for row, archive in zip(plan["records"], summary["records"], strict=True):
        if any(archive[k] != value for k, value in row.items()):
            raise ValueError("Record metadata mismatch")
        path = (background if row["annotation"] == "zero_declared" else root) / row["record"]
        start, info = inspect_edf(path)
        if info["sha256"] != row["sha256"] or info["duration_s"] != archive["duration_s"]:
            raise ValueError(f"EDF integrity failure: {path.name}")
        files.append((path.parent.name, start, row, path, info, archive))

    records = []
    output.mkdir(parents=True)
    for offset, gap, row, path, info, archive in _chronology(files):
        samples = int(info["duration_s"] * FS)
        events = verified_events(row, sidecars, hashes, samples)
        starts, ends, overlap = window_grid(samples, events)
        source = pilot / "features" / (path.name + ".npz")
        labels = verify_features(source, archive, row, starts)
        metrics = _quality_matrix(path, info)
        flags = metrics["flags"]
        flagged = flags.any(axis=1)
        destination = output / (path.name + ".quality.npz")
        with destination.open("xb") as stream:
            np.savez_compressed(
                stream, record=row["record"], subject=row["subject"],
                start_sample=starts, end_sample=ends, case_start_sample=offset + starts,
                ictal_samples=overlap, labels=labels, **metrics,
            )
        records.append({
            "record": row["record"], "subject": row["subject"], "case_offset_samples": offset,
            "gap_before_samples": gap, "reset_at_start": True, "file_samples": samples,
            "events": events, "annotation": "exact_pair_match" if events else "declared_zero",
            "sidecar_sha256": hashes.get(row["record"] + ".seizures"),
            "feature_sha256": archive["shard_sha256"],
            "quality_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "tail_samples": samples % WIDTH, "windows": len(starts),
            "flagged_windows": int(flagged.sum()),
            "flagged_by_label": {str(k): int((flagged & (labels == k)).sum()) for k in (-1, 0, 1)},
            "flags_by_channel": {k: np.count_nonzero(flags & v["bit"], axis=0).tolist()
                                 for k, v in RULES.items()},
            "flags_by_window": {k: int(np.any(flags & v["bit"], axis=1).sum())
                                for k, v in RULES.items()},
            "ictal_samples_in_tail": sum(b - a for a, b in events) - int(overlap.sum()),
        })
        print(path.name, len(starts), int(flagged.sum()), flush=True)

    totals = {
        key: sum(r[key] for r in records)
        for key in ("file_samples", "tail_samples", "windows", "flagged_windows", "ictal_samples_in_tail")
    }
    totals.update({
        "events": sum(len(r["events"]) for r in records),
        "gap_samples": sum(r["gap_before_samples"] or 0 for r in records),
        "flags_by_window": {k: sum(r["flags_by_window"][k] for r in records) for k in RULES},
        "flagged_by_label": {k: sum(r["flagged_by_label"][k] for r in records)
                             for k in ("-1", "0", "1")},
    })
    report = {
        "schema": "chbmit-qc-v1", "source_summary_sha256": summary_sha256,
        "protocol": plan["protocol"], "release": plan["release"],
        "fs": FS, "window_samples": WIDTH, "rules": RULES,
        "channels": list(COMMON_18_CHANNELS), "records": records, "totals": totals,
        "review_only": disputed, "versions": {"numpy": np.__version__, "wfdb": wfdb.__version__},
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    with (output / "quality.json").open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    return report
