"""Offline reconciliation of CHB-MIT 1.0.0 metadata and local standard EDF files."""
import hashlib
import math
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .chbmit import (
    COMMON_18_CHANNELS, _match_channels, _split_fields, subject_id, summary_blocks,
    summary_intervals,
)

# Pin the exact release inventory used in the original audit, including both RECORDS lists.
CHECKSUM_INDEX_SHA256 = "f1698efeb9fef887e55cedf6eda13386d9a888db663aec48b2aa194b7b753d2b"


def _metadata(root, metadata, key, digest):
    candidates = (root / key, metadata / key, metadata / Path(key).name,
                  metadata / f"chbmit_1.0.0_{key}")
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing release metadata: {key}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {key}")
    return data.decode("utf-8").replace("\r\n", "\n")


def _release(root, metadata):
    text = _metadata(root, metadata, "SHA256SUMS.txt", CHECKSUM_INDEX_SHA256)
    checksums = {}
    for line in text.splitlines():
        digest, key = line.split()
        checksums[key] = digest

    def records(key):
        text = _metadata(root, metadata, key, checksums[key])
        return [s.strip() for s in text.splitlines() if s.strip()]

    names = records("RECORDS")
    positives = set(records("RECORDS-WITH-SEIZURES"))
    sidecars = {key.removesuffix(".seizures") for key in checksums if key.endswith(".seizures")}
    if len(set(names)) != len(names) or set(names) != {k for k in checksums if k.endswith(".edf")}:
        raise ValueError("Inconsistent EDF file lists")
    if not (positives | sidecars) <= set(names):
        raise ValueError("Unknown EDF in release annotations")
    return checksums, names, positives, sidecars


def inspect_edf(path):
    """Check 1.0.0 EDF layout and duplicate derivations in bounded blocks.

    Return the recording time separately for within-case gap calculations only.
    Do not export the patient, recording text, absolute time or signal arrays.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        fixed = stream.read(256)
        if len(fixed) != 256 or fixed[:8].strip() != b"0":
            raise ValueError("Invalid standard EDF header")
        n = int(fixed[252:256])
        count = int(fixed[236:244])
        seconds = float(fixed[244:252])
        if (not 0 < n <= 256 or int(fixed[184:192]) != 256 * (n + 1)
                or count <= 0 or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("Unsupported EDF dimensions")
        start = datetime.strptime(fixed[168:184].decode("ascii"), "%d.%m.%y%H.%M.%S")
        header = stream.read(256 * n)
        if len(header) != 256 * n:
            raise ValueError("Truncated signal header")
        digest.update(fixed + header)

        def fields(offset, width=8):
            return _split_fields(header, offset * n, n, width)[0]

        labels = [v.upper() for v in fields(0, 16)]
        units = fields(96)
        scales = list(zip(*(map(float, fields(offset)) for offset in (104, 112, 120, 128))))
        samples = list(map(int, fields(216)))
        stride = sum(samples) * 2
        if min(samples) <= 0 or stride > 4_194_304 or path.stat().st_size != len(header) + 256 + stride * count:
            raise ValueError("Invalid EDF payload length or record size")

        indices, _ = _match_channels(labels, COMMON_18_CHANNELS)
        duplicates = []
        for label, i in zip(COMMON_18_CHANNELS, indices):
            if labels[i] != label:
                raise ValueError(f"Unverified channel alias for {label}")
            pmin, pmax, dmin, dmax = scales[i]
            if (not all(map(math.isfinite, scales[i])) or pmin >= pmax
                    or not -32768 <= dmin < dmax <= 32767 or units[i] != "uV"):
                raise ValueError(f"Invalid scale or units for {label}")
            if samples[i] / seconds != 256:
                raise ValueError(f"Unexpected sampling frequency for {label}")
            for j, other in enumerate(labels):
                if i == j or not re.fullmatch(rf"{label}(?:-\d+)?", other):
                    continue
                if (units[i], scales[i], samples[i]) != (units[j], scales[j], samples[j]):
                    raise ValueError(f"Conflicting duplicate header for {label}")
                duplicates.append([i, j])

        offsets = np.cumsum([0, *samples])
        remaining = count
        while remaining:
            size = min(remaining, 4_194_304 // stride)
            block = stream.read(stride * size)
            if len(block) != stride * size:
                raise ValueError("Truncated EDF payload")
            digest.update(block)
            raw = np.frombuffer(block, dtype="<i2").reshape(size, -1)
            for i, j in duplicates:
                if not np.array_equal(raw[:, offsets[i]:offsets[i+1]], raw[:, offsets[j]:offsets[j+1]]):
                    raise ValueError(f"Conflicting duplicate samples for {labels[i]}")
            remaining -= size

    return start, {
        "sha256": digest.hexdigest(), "duration_s": seconds * count, "channels": n,
        "indices": indices, "duplicate_pairs": duplicates, "unit": "uV", "fs_hz": 256,
    }


def _annotations(name, block, positive, sidecar):
    issues = []
    try:
        intervals = summary_intervals(name, block)
    except ValueError as exc:
        issues.append(str(exc))
        intervals = None
    if positive != sidecar or (intervals is not None and bool(intervals) != positive):
        issues.append("Release annotation sources disagree")
    return {
        "positive_list": positive, "sidecar_list": sidecar,
        "annotation": "unknown" if issues else ("seizure" if intervals else "zero_declared"),
        "intervals_s": None if issues else intervals, "issues": issues,
    }


def _local_checks(path, row, digest, timeline):
    try:
        start, info = inspect_edf(path)
    except ValueError as exc:
        row["issues"].append(str(exc))
        return
    row["edf"] = info
    if info["sha256"] != digest:
        row["issues"].append("EDF checksum mismatch")
        return
    intervals = row["intervals_s"]
    if intervals and intervals[-1][1] > info["duration_s"]:
        row["issues"].append("Seizure beyond EDF duration")
    timeline.append((start, row))


def build_manifest(root, metadata):
    """Reconcile verified metadata with local files. Never infer negatives from absence.

    The output is an inventory only. A matching sidecar name does not verify its
    event times. Elapsed gaps refer to consecutive *local* files in one case.
    """
    root, metadata = Path(root), Path(metadata)
    if not root.is_dir():
        raise FileNotFoundError("Missing CHB-MIT data directory")
    hashes, names, positives, sidecars = _release(root, metadata)
    extras = {p.relative_to(root).as_posix() for p in root.rglob("*.edf")} - set(names)
    if extras:
        raise ValueError(f"{len(extras)} local EDFs outside the pinned release")

    rows = []
    cases = sorted({key.split("/")[0] for key in names})
    for case in cases:
        key = f"{case}/{case}-summary.txt"
        blocks = summary_blocks(_metadata(root, metadata, key, hashes[key]))
        timeline = []
        for record in names:
            if not record.startswith(case + "/"):
                continue
            path = root / record
            block = blocks.pop(path.name, None)
            row = {
                "record": record, "case": case, "subject": subject_id(case),
                "local": path.is_file(), "edf": None, "gap_from_previous_local_s": None,
                **_annotations(path.name, block, record in positives, record in sidecars),
            }
            if row["local"]:
                _local_checks(path, row, hashes[record], timeline)
            rows.append(row)
        if blocks:
            raise ValueError(f"Unlisted recording in {case} summary")
        previous_end = None
        for start, row in sorted(timeline, key=lambda pair: pair[0]):
            if previous_end is not None:
                gap = (start - previous_end).total_seconds()
                row["gap_from_previous_local_s"] = gap
                if gap < 0:
                    row["issues"].append("Overlapping local EDFs")
            previous_end = start + timedelta(seconds=row["edf"]["duration_s"])

    local = [r for r in rows if r["local"]]
    checked = [r for r in local if not r["issues"]]
    return {
        "schema_version": 1, "release": "chbmit/1.0.0",
        "checksum_index_sha256": CHECKSUM_INDEX_SHA256,
        "channel_order": list(COMMON_18_CHANNELS),
        "summary": {
            "files": len(rows), "cases": len(cases),
            "subjects": len({r["subject"] for r in rows}),
            "annotations": dict(Counter(r["annotation"] for r in rows)),
            "local_files": len(local), "missing_files": len(rows) - len(local),
            "local_with_issues": len(local) - len(checked),
            "checked_subjects": len({r["subject"] for r in checked}),
            "checked_events": sum(len(r["intervals_s"]) for r in checked),
            "checked_file_seconds": sum(r["edf"]["duration_s"] for r in checked),
            "checked_zero_declared_files": sum(r["annotation"] == "zero_declared" for r in checked),
        },
        "recordings": rows,
    }
