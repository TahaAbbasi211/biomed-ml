"""Frozen CHB-MIT background pilot and bounded acquisition from PhysioNet."""
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

import numpy as np
import scipy

from ..features.eeg_multichannel import MultiChannelEEGFeatures
from .chbmit import (
    CHBMITDataset, COMMON_18_CHANNELS, DEFAULT_COHORT_FILES, iter_edf_channels,
    subject_id, summary_blocks,
)
from .chbmit_manifest import CHECKSUM_INDEX_SHA256, _annotations, _metadata, _release, inspect_edf

MAX_EDF_BYTES = 64 * 1024**2
RESERVE_BYTES = 4 * 1024**3
BASE_URL = "https://physionet.org/files/chbmit/1.0.0/"
# Digest of the original pre-acquisition plan, including order and annotations.
PLAN_SHA256 = "cc06a93d25b3292a095dc6a58408f8c9f4f0fca7006164c842c1ff128e5e9182"


def frozen_plan_json(plan):
    """Require the exact v1 pilot before fetching or processing any recordings."""
    encoded = json.dumps(plan, indent=2, allow_nan=False) + "\n"
    if hashlib.sha256(encoded.encode("utf-8")).hexdigest() != PLAN_SHA256:
        raise ValueError("Plan differs from the frozen CHB-MIT background pilot")
    return encoded


def pilot_plan(root, metadata):
    """Select the first confirmed zero-count EDF in RECORDS for each original case.

    No signal data, local availability, model predictions or outcomes enter selection.
    """
    root, metadata = Path(root), Path(metadata)
    hashes, names, positives, sidecars = _release(root, metadata)
    rows = []
    subjects = set()
    for case, originals in DEFAULT_COHORT_FILES.items():
        subject = subject_id(case)
        if subject in subjects:
            raise ValueError(f"Repeated subject in pilot: {subject}")
        subjects.add(subject)
        key = f"{case}/{case}-summary.txt"
        blocks = summary_blocks(_metadata(root, metadata, key, hashes[key]))
        background = None
        baseline = []
        for record in names:
            if not record.startswith(case + "/"):
                continue
            name = Path(record).name
            evidence = _annotations(name, blocks.get(name), record in positives, record in sidecars)
            row = {
                "record": record, "subject": subject, "sha256": hashes[record],
                "annotation": evidence["annotation"], "intervals_s": evidence["intervals_s"],
            }
            if name in originals:
                if evidence["annotation"] != "seizure":
                    raise ValueError(f"Unverified original recording: {record}")
                baseline.append(row)
            elif background is None and evidence["annotation"] == "zero_declared":
                background = row
        if background is None or len(baseline) != len(originals):
            raise ValueError(f"Incomplete pilot for {case}")
        rows.extend([*baseline, background])

    return {
        "protocol": "chbmit-background-v1", "release": "chbmit/1.0.0",
        "checksum_index_sha256": CHECKSUM_INDEX_SHA256,
        "selection": "first zero_declared in RECORDS for each historical case",
        "records": rows,
    }


def acquire_background(row, directory):
    """Fetch one verified background EDF, preserving existing files and the disk reserve."""
    record = row["record"]
    if (row["annotation"] != "zero_declared" or row["intervals_s"] != []
            or not re.fullmatch(r"(chb\d{2})/\1_\d+\+?\.edf", record)
            or Path(record).parts[0] not in DEFAULT_COHORT_FILES):
        raise ValueError("Expected a pilot background record")
    destination = Path(directory) / record
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        with destination.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Existing file failed checksum: {record}")
        return "reused"
    if shutil.disk_usage(destination.parent).free < RESERVE_BYTES + MAX_EDF_BYTES:
        raise OSError("Insufficient free space for background EDF and disk reserve")

    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        temp = Path(scratch) / "download"
        digest = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(BASE_URL + record, timeout=90) as response, temp.open("xb") as out:
            if int(response.headers.get("Content-Length", 0)) > MAX_EDF_BYTES:
                raise ValueError(f"Download exceeds pilot limit: {record}")
            while chunk := response.read(1024**2):
                size += len(chunk)
                if size > MAX_EDF_BYTES:
                    raise ValueError(f"Download exceeds pilot limit: {record}")
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != row["sha256"]:
            raise ValueError(f"Download failed checksum: {record}")
        # Publish only verified bytes, atomically refusing any concurrent writer.
        os.link(temp, destination)
    return "downloaded"


def recording_features(path, intervals, scratch, *, batch_size=32):
    """Build 52 features per full 4 s window with bounded memory.

    Keep the original offline filtering context for each complete channel.
    Spool one recording to disk, then read small time batches across channels.
    No window is subsampled, including those marked -1 by the boundary guard.
    """
    if not isinstance(batch_size, int) or not 1 <= batch_size <= 64:
        raise ValueError("batch_size must be an integer from 1 to 64")
    dataset = CHBMITDataset(max_neg_per_pos=None, use_cache=False)
    transform = MultiChannelEEGFeatures(fs=dataset.target_fs)
    width = int(dataset.window_sec * dataset.target_fs)
    with tempfile.TemporaryFile(dir=scratch) as stream:
        samples = None
        for signal, fs, _ in iter_edf_channels(path, COMMON_18_CHANNELS):
            if fs != 256 or len(signal) > 4 * 3600 * 256:
                raise ValueError("Pilot requires 256 Hz channels up to four hours long")
            if intervals and intervals[-1][1] > len(signal) / fs:
                raise ValueError("Seizure exceeds recording")
            filtered = dataset._preprocess_signal(signal[None, :], fs)[0]
            if samples is None:
                samples = len(filtered)
            if len(filtered) != samples:
                raise ValueError("Inconsistent channel length")
            filtered.tofile(stream)

        count = samples // width
        if not count:
            raise ValueError("Recording contains no complete window")
        features = np.empty((count, len(transform.feature_names)), dtype=np.float64)
        n_channels = len(COMMON_18_CHANNELS)
        for start in range(0, count, batch_size):
            size = min(batch_size, count - start)
            batch = np.empty((size, n_channels, width), dtype=np.float32)
            for i in range(n_channels):
                stream.seek(4 * (i * samples + start * width))
                chunk = np.fromfile(stream, dtype=np.float32, count=size * width)
                batch[:, i] = chunk.reshape(size, width)
            features[start:start + size] = transform.transform(batch)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite pilot features")
    return {
        "features": features, "labels": dataset.window_labels(count, intervals),
        "start_sample_256hz": np.arange(count, dtype=np.int64) * 1024,
    }


def extract_pilot(plan, root, background, output):
    """Process only the frozen cohort, even when called outside the CLI."""
    return _extract_records(json.loads(frozen_plan_json(plan)), root, background, output)


def _extract_records(plan, root, background, output):
    """Verify every file before extraction. A complete run has a final summary."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new run directory to preserve previous results")
    if shutil.disk_usage(output.parent).free < RESERVE_BYTES + 192 * 1024**2:
        raise OSError("Insufficient space for pilot scratch and results")
    started = time.perf_counter()
    verified = []
    timeline = {}
    seen = set()
    for row in plan["records"]:
        case, name = row["record"].split("/", 1)
        if (case not in DEFAULT_COHORT_FILES or row["subject"] != subject_id(case)
                or not re.fullmatch(rf"{case}_\d+\+?\.edf", name) or name in seen):
            raise ValueError(f"Invalid or duplicate pilot identity: {row['record']}")
        seen.add(name)
        directory = background if row["annotation"] == "zero_declared" else root
        path = Path(directory) / row["record"]
        start, info = inspect_edf(path)
        intervals = row["intervals_s"]
        if info["sha256"] != row["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        if info["duration_s"] > 4 * 3600:
            raise ValueError("Recording exceeds the pilot duration budget")
        if (row["annotation"] not in {"seizure", "zero_declared"} or intervals is None
                or bool(intervals) != (row["annotation"] == "seizure")
                or (intervals and intervals[-1][1] > info["duration_s"])):
            raise ValueError(f"Invalid annotation: {path.name}")
        timeline.setdefault(path.parent.name, []).append((start, info["duration_s"], path.name))
        verified.append((path, row, info))

    gaps = {}
    for files in timeline.values():
        previous_end = None
        for start, duration, name in sorted(files):
            gap = None if previous_end is None else (start - previous_end).total_seconds()
            if gap is not None and gap < 0:
                raise ValueError(f"Overlapping EDFs: {name}")
            gaps[name] = gap
            previous_end = start + timedelta(seconds=duration)

    output.mkdir()
    records = []
    for path, row, info in verified:
        arrays = recording_features(path, row["intervals_s"], output)
        labels = arrays["labels"]
        shard = output / (path.name + ".npz")
        with shard.open("xb") as stream:
            np.savez(stream, **arrays, record=row["record"], subject=row["subject"])
        with shard.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        records.append({
            **row, "duration_s": info["duration_s"], "gap_s": gaps[path.name],
            "edf_bytes": path.stat().st_size, "shard_sha256": digest,
            "shard_bytes": shard.stat().st_size,
            "windows": len(labels), "ictal": int(np.count_nonzero(labels == 1)),
            "background": int(np.count_nonzero(labels == 0)), "guard": int(np.count_nonzero(labels == -1)),
            "tail_s": info["duration_s"] - 4 * len(labels),
        })
        print(path.name, len(labels), "windows", flush=True)

    totals = {
        key: sum(r[key] for r in records)
        for key in ("duration_s", "tail_s", "windows", "ictal", "background", "guard", "shard_bytes")
    }
    summary = {
        "protocol": plan["protocol"], "release": plan["release"],
        "subjects": len({r["subject"] for r in records}), "totals": totals,
        "parameters": {"window_s": 4, "guard_s": 10, "target_hz": 128,
                       "filter": "offline Butterworth order 3, 0.5-40 Hz",
                       "batch_windows": 32, "negative_sampling": False},
        "features": MultiChannelEEGFeatures().feature_names,
        "channel_order": list(COMMON_18_CHANNELS), "records": records,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "elapsed_s": time.perf_counter() - started,
    }
    encoded = json.dumps(summary, indent=2, allow_nan=False)
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    return summary
