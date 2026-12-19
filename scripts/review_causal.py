"""Run the frozen Part 4 review. No tuning or external device access."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from threadpoolctl import threadpool_limits

from biomed.datasets import chbmit, mitbih
from biomed.datasets.chbmit_artifacts import load_index
from biomed.evaluation.causal_replay import beat_pairs
from biomed.evaluation.causal_review import audit_ecg, filter_review, paired_review, percentiles
from biomed.evaluation.seizure_events import summarize
from biomed.streaming import ECGStream, EEGStream
from biomed.streaming_inference import EEGDetector

ROOT = Path(__file__).resolve().parents[1]
CONFIG = dict(fs=256, channels=chbmit.COMMON_18_CHANNELS, unit="uV")


def _excerpt(record, seconds):
    blocks = chbmit.iter_chbmit_blocks(chbmit.DEFAULT_ROOT / record)
    x = np.concatenate(list(islice(blocks, seconds)), axis=1)
    if x.shape != (18, 256 * seconds):
        raise ValueError("Unexpected replay clock")
    return x


def eeg_control():
    """Recreate the prefix-control model and a separate patient's first 240 seconds."""
    source = "chb01/chb01_03.edf"
    train = EEGStream(source, **CONFIG).push(source, 0, _excerpt(source, 3100))
    events = chbmit.parse_summary(chbmit.DEFAULT_ROOT / "chb01/chb01-summary.txt")
    labels = chbmit.CHBMITDataset(use_cache=False).window_labels(len(train), events[Path(source).name])
    model = EEGDetector(train, labels, ["chb01"] * len(train), threshold=.5)
    record = "chb02/chb02_16.edf"
    return model, record, _excerpt(record, 240)


def paced_control(model, record, x):
    """Pace a 96-second segment in quarter-second packets after a contiguous prefix."""
    model.reset(record, **CONFIG)
    baseline = model.push(record, 0, x)
    model.reset(record, **CONFIG)
    model.push(record, 0, x[:, :120 * 256])
    emitted, packets, notifications, service = [], [], [], []
    clock = perf_counter()
    for pos in range(120 * 256, 216 * 256, 64):
        due = clock + (pos + 64) / 256 - 120
        sleep(max(0., due - perf_counter()))
        start = perf_counter()
        batch = model.push(record, pos, x[:, pos:pos + 64])
        finished = perf_counter()
        packets.append(1000 * (finished - due))
        service.append(1000 * (finished - start))
        for decision in batch:
            emitted.append(decision)
            if decision.notification:
                notifications.append((decision.available_at / 256, 1000 * (finished - due)))
    expected = baseline[30:54]
    np.testing.assert_allclose([r.score for r in emitted], [r.score for r in expected],
                               rtol=1e-10, atol=1e-10)
    if [(r.available_at, r.notification, r.warning) for r in emitted] != [
            (r.available_at, r.notification, r.warning) for r in expected]:
        raise ValueError("Paced replay differs from batch decisions")
    # Use annotations only after the final packet.
    events = chbmit.parse_summary(chbmit.DEFAULT_ROOT / "chb02/chb02-summary.txt")
    a, b = events[Path(record).name][0]
    hit = next((t - a + lag / 1000 for t, lag in notifications if a <= t < b), None)
    return {
        "seconds": 96, "packets": len(packets), "decisions": len(emitted),
        "service_ms_p50_p95_p99": percentiles(service),
        "due_to_return_ms_p50_p95_p99": percentiles(packets),
        "max_due_to_return_ms": max(packets), "over_250ms": sum(t > 250 for t in packets),
        "notifications": len(notifications),
        "notification_lag_ms_p50_p95_p99": percentiles([lag for _, lag in notifications]),
        "first_matched_notification_from_onset_s": hit,
    }


def stress_control(model, record, x):
    """Fixed engineering challenges. No clinical artifact labels or automatic gating."""
    rng = np.random.default_rng(42)
    trials = {}
    for mode in ("original", "noise", "flat_channel", "gain", "all_flat", "gap"):
        signal = x.copy()
        span = slice(128 * 256, 160 * 256)
        if mode == "noise":
            signal[:, span] += rng.normal(0., 50., signal[:, span].shape)
        elif mode == "flat_channel":
            signal[0, span] = 0.
        elif mode == "gain":
            signal[0, span] *= 5.
        elif mode == "all_flat":
            signal[:, span] = 0.
        model.reset(record, **CONFIG)
        if mode == "gap":
            rows = model.push(record, 0, signal[:, :span.start])
            try:
                model.push(record, span.stop, signal[:, span.stop:])
            except ValueError as exc:
                if "discontinuity" not in str(exc):
                    raise
            else:
                raise ValueError("Unannounced EEG gap accepted")
            model.reset(record, start=span.stop, **CONFIG)
            rows.extend(model.push(record, span.stop, signal[:, span.stop:]))
        else:
            rows = model.push(record, 0, signal)
        scores = {r.available_at: r.score for r in rows}
        if mode == "original":
            reference = scores
        changes = [abs(v - reference[t]) for t, v in scores.items()]
        trials[mode] = {"decisions": len(rows), "notifications": sum(r.notification for r in rows),
                        "warning_frames": sum(r.warning for r in rows),
                        "max_score_shift": max(changes)}
    return trials


def ecg_stress():
    """Fixed 60 s 1 Hz synthetic pulse train with a 20 s middle perturbation."""
    rng = np.random.default_rng(42)
    result = {}
    centers = np.arange(180, 60 * 360, 360)
    for mode in ("original", "noise", "flat", "low_gain", "gap"):
        stream = ECGStream("fixture", fs=360, lead="MLII", unit="mV")
        x = np.zeros(60 * 360)
        for t in centers:
            x[t - 8:t + 9] = np.exp(-np.arange(-8, 9) ** 2 / 12)
        span = slice(20 * 360, 40 * 360)
        if mode == "noise":
            x[span] += rng.normal(0., .3, 20 * 360)
        elif mode == "flat":
            x[span] = 0.
        elif mode == "low_gain":
            x[span] *= .1
        ref = centers
        rows = stream.push("fixture", 0, x[None, :span.start])
        if mode == "gap":
            stream.reset("fixture", start=span.stop)
            ref = centers[(centers < span.start) | (centers >= span.stop)]
        else:
            rows.extend(stream.push("fixture", span.start, x[None, span]))
        rows.extend(stream.push("fixture", span.stop, x[None, span.stop:]))
        found = len(beat_pairs(rows, ref))
        result[mode] = {"expected": len(ref), "matched": found, "extras": len(rows) - found}
    return result


def _read(path):
    return json.loads(path.read_bytes())


def compare_runs(offline, causal, quality, plan):
    """Verify local summaries against the published aggregate before pairing."""
    earlier = _read(ROOT / "docs/chbmit_events_summary.json")
    current = _read(ROOT / "docs/causal_replay_summary.json")["eeg"]
    digest = current["quality_sha256"]
    if earlier["coverage"]["quality_sha256"] != digest:
        raise ValueError("Different quality indexes")
    index = load_index(quality, digest, _read(plan))
    for arm, expected in ((_read(offline / "summary.json"), earlier),
                          (_read(causal / "summary.json")["eeg"], current)):
        for key in ("fixed", "nested", "grid", "model", "selected_counts"):
            if arm[key] != expected[key]:
                raise ValueError("Changed benchmark results")
    paths = [offline / "folds.json", causal / "eeg_folds.json"]
    a, b = map(_read, paths)
    comparison = {"fold_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]}
    for policy in ("fixed", "nested"):
        for folds, expected in ((a, earlier), (b, current)):
            records = [r for f in folds for r in f["policies"][policy]["records"].values()]
            if summarize(records) != expected[policy]["pooled"]:
                raise ValueError("Fold totals disagree with the aggregate report")
        comparison[policy] = paired_review(a, b, index, policy)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("offline", "causal", "quality", "plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if (ROOT / "outputs/part4").resolve() not in args.output.resolve().parents:
        parser.error("Choose a new directory under outputs/part4/")
    args.output.mkdir(parents=True)

    def write(name, data):
        with (args.output / name).open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")

    with threadpool_limits(limits=1):
        result = {
            "protocol": "causal-review-v1",
            "paired_causal_minus_offline": compare_runs(
                args.offline, args.causal, args.quality, args.plan),
            "filters": filter_review(),
            "ecg_stress": ecg_stress(),
        }
        ecg, records = audit_ecg(mitbih.DEFAULT_ROOT)
        previous = _read(args.causal / "ecg_records.json")
        if set(records) != set(previous) or any(
                row[key] != previous[r][key] for r, row in records.items()
                for key in ("references", "candidates", "matched", "missed", "unmatched_candidates")):
            raise ValueError("DS1 counts changed")
        result["ecg"] = ecg
        write("records.json", records)
        print("DS1 replay verified. Starting paced control.", flush=True)
        control = eeg_control()
        result["paced"] = paced_control(*control)
        result["eeg_stress"] = stress_control(*control)
        write("review.json", result)


if __name__ == "__main__":
    main()
