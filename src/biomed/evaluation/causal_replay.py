"""Bounded input replay utilities. Reference annotations are for evaluation only."""
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import wfdb

from ..datasets.chbmit import COMMON_18_CHANNELS, iter_chbmit_blocks
from ..datasets.mitbih import AAMI_MAP, DS1, subject_ids_for
from ..streaming import EEGStream, ECGStream


def replay_eeg(path, record, expected_sha256, *, records_per_block=1):
    """Check immutable file integrity outside the signal path, then read one EDF block at a time."""
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("EDF digest mismatch")
    processor = EEGStream(record, fs=256, channels=COMMON_18_CHANNELS, unit="uV")
    rows, times = [], []
    for block in iter_chbmit_blocks(path, records_per_block):
        start = perf_counter()
        frames = processor.push(record, processor.next_sample, block)
        elapsed = perf_counter() - start
        if frames:
            times.append(elapsed)
        for frame in frames:
            if frame.anchor != len(rows) * 1024 or frame.available_at != frame.anchor + 1024:
                raise ValueError("Incorrect causal feature grid")
            rows.append(frame.features)
    return np.stack(rows), processor.next_sample, times


def beat_pairs(frames, references, tolerance=54):
    """Return candidate and reference indices in earliest feasible matching order."""
    refs = np.asarray(references)
    if (refs.ndim != 1 or (refs.size and refs.dtype.kind not in "iu")
            or np.any(refs < 0) or np.any(refs[1:] <= refs[:-1])
            or type(tolerance) is not int or tolerance < 0
            or any(a.anchor >= b.anchor for a, b in zip(frames, frames[1:]))):
        raise ValueError("Expected strictly ordered beats and nonnegative tolerance")
    pairs = []
    j = 0
    for i, frame in enumerate(frames):
        while j < len(refs) and refs[j] < frame.anchor - tolerance:
            j += 1
        if j < len(refs) and refs[j] <= frame.anchor + tolerance:
            pairs.append((i, j))
            j += 1
    return pairs


def match_beats(frames, references, tolerance=54):
    """Match sorted anchors one-to-one within +/-150 ms at 360 Hz by default.

    Earliest feasible ordered pairing maximizes cardinality. Latencies are
    signed and include the confirmation sample but exclude transport time.
    """
    pairs = beat_pairs(frames, references, tolerance)
    return ([frames[i].available_at - int(references[j]) for i, j in pairs],
            [frames[i].anchor - int(references[j]) for i, j in pairs])


def beat_summary(references, candidates, delays, errors):
    """Report detection, timing and localization separately from beat classification."""
    found = len(delays)
    return {
        "references": references, "candidates": candidates, "matched": found,
        "missed": references - found, "unmatched_candidates": candidates - found,
        "sensitivity": found / references if references else None,
        "precision": found / candidates if candidates else None,
        "delay_ms_p05_p50_p95": (np.percentile(delays, [5, 50, 95]) * 1000 / 360).tolist()
        if found else None,
        "median_absolute_anchor_error_ms": float(np.median(np.abs(errors)) * 1000 / 360)
        if found else None,
    }


def mlii_index(names, units, fs):
    """Resolve the actual lead including the reversed lead order of record 114."""
    if fs != 360 or list(names).count("MLII") != 1 or len(names) != len(units):
        raise ValueError("Expected exactly one MLII at 360 Hz")
    channel = list(names).index("MLII")
    if units[channel] != "mV":
        raise ValueError("Expected MLII in mV")
    return channel


def replay_ds1(root):
    """Replay DS1 only. Hold one WFDB file in memory and push 100 ms blocks."""
    delays, errors, times, buffering = [], [], [], []
    details = {}
    references = candidates = samples = 0
    for record in DS1:
        path = str(Path(root) / record)
        data = wfdb.read_record(path, layout="uniform")
        channel = mlii_index(data.sig_name, data.units, data.fs)
        signal = data.p_signal[:, channel]
        processor = ECGStream(record, fs=data.fs, lead=data.sig_name[channel],
                              unit=data.units[channel])
        frames = []
        for i in range(0, len(signal), 36):
            block = signal[None, i:i + 36]
            start = perf_counter()
            batch = processor.push(record, i, block)
            times.append(perf_counter() - start)
            for frame in batch:
                buffering.append(i + block.shape[1] - frame.available_at)
            frames.extend(batch)
        # Read the reference only after all detections have been emitted.
        ann = wfdb.read_annotations(path, annotator="atr")
        ref = [int(s) for s, symbol in zip(ann.sample, ann.symbol, strict=True)
               if symbol in AAMI_MAP]
        delta, err = match_beats(frames, ref)
        delays.extend(delta)
        errors.extend(err)
        references += len(ref)
        candidates += len(frames)
        samples += len(signal)
        details[record] = beat_summary(len(ref), len(frames), delta, err)
    result = beat_summary(references, candidates, delays, errors)
    result.update({
        "schema": ECGStream.schema, "subset": "DS1", "records": len(details),
        "subjects": len(set(subject_ids_for(DS1))), "samples": samples,
        "tolerance_samples": 54, "block_samples": 36,
        "push_ms_p50_p95": (np.percentile(times, [50, 95]) * 1000).tolist(),
        "buffer_ms_p50_p95": (np.percentile(buffering, [50, 95]) * 1000 / 360).tolist()
        if buffering else None,
    })
    return result, details
