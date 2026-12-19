"""Post-hoc controls for signal replay. None of these diagnostics tune the detector."""
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import freqz, freqz_sos, lfilter, sosfilt, sosfilt_zi
import wfdb

from ..datasets.mitbih import AAMI_MAP, DS1
from ..datasets.chbmit import COMMON_18_CHANNELS
from ..streaming import ECGStream, EEGStream
from .causal_replay import beat_pairs, mlii_index
from .chbmit_event_review import _validate_folds
from .seizure_events import paired_patient_differences, summarize


def completion_time(previous, block_end, elapsed):
    """Simulated serial consumer in seconds, given paced block arrivals and measured CPU service."""
    return max(previous, block_end) + elapsed


def _trace(signal, stream):
    """Reconstruct all energy maxima before rejection on a single forward pass."""
    x = sosfilt(stream._sos, signal, zi=sosfilt_zi(stream._sos) * signal[0])[0]
    power = sosfilt(stream._qrs, x) ** 2
    fast = lfilter([.06], [1., -.94], power)
    slow = lfilter([.002], [1., -.998], power)
    maxima = np.flatnonzero((fast[1:-1] > fast[:-2]) & (fast[1:-1] >= fast[2:])) + 1
    maxima = maxima[maxima + 2 >= stream.pre + stream.lookback]
    anchors = []
    accepted = []
    passed = []
    for m in maxima:
        end = int(m + 2)
        left = end - stream.lookback
        a = left + int(np.argmax(np.abs(x[left:end])))
        anchors.append(a)
        if fast[m] <= max(.001, 3 * slow[m + 1]):
            continue
        passed.append(a)
        if not accepted or a - accepted[-1][0] >= stream.refractory:
            accepted.append((a, end))
    return np.sort(anchors), np.sort(passed), accepted


def _near(positions, value, tolerance):
    i = np.searchsorted(positions, value - tolerance)
    return i < len(positions) and positions[i] <= value + tolerance


def miss_pattern(ref, anchors, passed, emitted, tolerance=54):
    """Describe the furthest observed processing stage near a missed reference."""
    if _near(emitted, ref, tolerance):
        return "matching_competition"
    if _near(passed, ref, tolerance):
        return "refractory"
    if _near(anchors, ref, tolerance):
        return "below_energy_gate"
    if ref + tolerance < ECGStream.pre:
        return "before_eligible_anchor"
    return "no_nearby_anchor"


def percentiles(values):
    return np.percentile(values, [50, 95, 99]).tolist() if len(values) else None


def filter_review():
    """Measure linear stages before decimation or nonlinear energy detection."""
    eeg = EEGStream("fixture", fs=256, channels=COMMON_18_CHANNELS, unit="uV")
    ecg = ECGStream("fixture", fs=360, lead="MLII", unit="mV")
    result = {}
    for name, fs, sections, taps in [
        ("eeg", eeg.fs, eeg._sos, eeg._fir),
        ("ecg", ecg.fs, ecg._sos, [1.]),
        ("qrs", ecg.fs, np.vstack([ecg._sos, ecg._qrs]), [1.]),
    ]:
        def response(f):
            return (freqz_sos(sections, worN=f, fs=fs)[1]
                    * freqz(taps, worN=f, fs=fs)[1])

        hz = np.array([.5, 1., 5., 10., 18., 40., 64.])
        step_hz = .0001
        phase = np.angle(response(hz + step_hz) * response(hz - step_hz).conj())
        delay_ms = -1000 * phase / (4 * np.pi * step_hz)
        step = lfilter(taps, [1.], sosfilt(sections, np.ones(12 * fs)))
        outside = np.flatnonzero(abs(step) >= .01 * max(abs(step)))
        result[name] = {
            "hz": hz.tolist(), "gain_db": (20 * np.log10(abs(response(hz)))).tolist(),
            "group_delay_ms": delay_ms.tolist(),
            "step_1pct_s": (int(outside[-1]) + 1) / fs if outside[-1] < len(step) - 1 else None,
        }
        if name == "eeg":
            result[name]["stopband_peak_db"] = float(
                20 * np.log10(max(abs(response(np.linspace(64, 128, 8193))))))
    return result


def paired_review(offline, causal, index, policy, draws=2000, seed=42):
    """Equal-patient paired changes on identical exposure. Delay uses shared hits only."""
    for folds in (offline, causal):
        _validate_folds(folds, index)
        seen = set()
        for fold in folds:
            for key, row in fold["policies"][policy]["records"].items():
                if key in seen:
                    raise ValueError("Repeated paired recording")
                seen.add(key)
                for event in row["events"]:
                    onset = next((w["onset"] for w in row["alarms"]
                                  if event["start"] <= w["onset"] < event["end"]), None)
                    latency = None if onset is None else (onset - event["start"]) / 256
                    if latency != event["latency_s"]:
                        raise ValueError("Detection time disagrees with notification clock")
    pairs, delays = [], []
    transitions = Counter()
    old = {f["test"]: f for f in offline}
    for fold in sorted(causal, key=lambda f: f["test"]):
        previous = old[fold["test"]]
        a, b = [item["policies"][policy] for item in (previous, fold)]
        if a["threshold"] != b["threshold"]:
            raise ValueError("This comparison requires matching thresholds")
        changes = []
        for key in a["records"]:
            row = index[key]
            outcomes = []
            for arm in (a, b):
                r = arm["records"][key]
                if (r["samples"] != row["windows"] * 1024
                        or [[e["start"], e["end"]] for e in r["events"]] != row["events"]):
                    raise ValueError("Mismatched paired exposure or event clock")
                outcomes.append([e["latency_s"] for e in r["events"]])
            for earlier, current in zip(*outcomes, strict=True):
                if earlier is not None and current is not None:
                    transitions["both"] += 1
                    changes.append(current - earlier)
                elif earlier is None and current is None:
                    transitions["neither"] += 1
                else:
                    transitions["offline_only" if current is None else "causal_only"] += 1
        for arm in (a, b):
            if summarize(arm["records"].values()) != arm["summary"]:
                raise ValueError("Inconsistent patient summary")
        pairs.append((a["summary"], b["summary"]))
        delays.append(float(np.mean(changes)) if changes else np.nan)

    result = paired_patient_differences(pairs, draws, seed)
    result["event_transitions"] = {key: transitions[key] for key in
                                   ("both", "offline_only", "causal_only", "neither")}
    selection = np.random.default_rng(seed).integers(len(pairs), size=(draws, len(pairs)))
    sample = np.array(delays)[selection]
    means = np.nanmean(sample[np.isfinite(sample).any(axis=1)], axis=1)
    result["shared_hit_delay_s"] = {
        "subjects": int(np.isfinite(delays).sum()), "valid": len(means),
        "mean_change": float(np.nanmean(delays)) if np.isfinite(delays).any() else None,
        "percentile_95": np.percentile(means, [2.5, 97.5]).tolist() if len(means) else None,
    }
    return result


def audit_ecg(root):
    """Replay all DS1 records in 100 ms blocks, then join references and inspect errors."""
    details = {}
    total = Counter()
    classes = Counter()
    misses = Counter()
    delays = []
    for record in DS1:
        path = str(Path(root) / record)
        data = wfdb.read_record(path, layout="uniform")
        x = data.p_signal[:, mlii_index(data.sig_name, data.units, data.fs)]
        stream = ECGStream(record, fs=360, lead="MLII", unit="mV")
        frames, delivery = [], []
        finish = 0.
        counts = Counter()
        for start in range(0, len(x), 36):
            block = x[None, start:start + 36]
            begin = perf_counter()
            batch = stream.push(record, start, block)
            elapsed = perf_counter() - begin
            end = (start + block.shape[1]) / 360
            finish = completion_time(finish, end, elapsed)
            counts["blocks"] += 1
            counts["late_blocks"] += int(finish > end + .1)
            frames.extend(batch)
            delivery.extend([finish] * len(batch))

        anchors, passed, accepted = _trace(x, stream)
        if accepted != [(f.anchor, f.available_at) for f in frames]:
            raise ValueError("Block and reference ECG decisions differ")
        emitted = [f.anchor for f in frames]
        ann = wfdb.read_annotations(path, annotator="atr")
        ref, labels = zip(*[(int(s), AAMI_MAP[c])
                            for s, c in zip(ann.sample, ann.symbol, strict=True) if c in AAMI_MAP])
        pairs = beat_pairs(frames, ref)
        used = {i for i, _ in pairs}
        matched = {j for _, j in pairs}
        delays.extend(1000 * (delivery[i] - ref[j] / 360) for i, j in pairs)
        errors = Counter()
        for j, s in enumerate(ref):
            classes[labels[j]] += 1
            if j not in matched:
                misses[labels[j]] += 1
                errors[labels[j]] += 1
                counts[miss_pattern(s, anchors, passed, emitted)] += 1
        for i, anchor in enumerate(emitted):
            if i not in used:
                if _near(ref, anchor, 54):
                    counts["extra_competing"] += 1
                elif _near(ref, anchor, 108):
                    counts["extra_150_to_300ms"] += 1
                else:
                    counts["extra_beyond_300ms"] += 1
        counts.update(references=len(ref), candidates=len(frames), matched=len(pairs),
                      missed=len(ref) - len(pairs), unmatched_candidates=len(frames) - len(pairs),
                      matched_75ms=len(beat_pairs(frames, ref, 27)),
                      matched_100ms=len(beat_pairs(frames, ref, 36)))
        total.update(counts)
        details[record] = {**counts, "misses_by_class": dict(errors)}
    return {**total, "references_by_class": dict(classes), "misses_by_class": dict(misses),
            "reference_to_delivery_ms_p50_p95_p99": percentiles(delays)}, details
