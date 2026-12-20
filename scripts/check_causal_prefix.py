"""Real-data prefix invariance checks for the frozen pilot and MIT-BIH DS1.

This is a numerical control, not a held-out model performance estimate.
"""
import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import wfdb
from threadpoolctl import threadpool_limits

from biomed.datasets import chbmit, mitbih
from biomed.evaluation.causal_replay import mlii_index
from biomed.streaming import ECGStream, EEGStream
from biomed.streaming_inference import EEGDetector


def check_stream(kind, config, record, x, cut):
    """Compare single and variable blocks, then perturb only the unobserved suffix."""
    full = kind(record, **config).push(record, 0, x)
    stream = kind(record, **config)
    rng = np.random.default_rng(42)
    pieces = []
    i = 0
    while i < x.shape[1]:
        block = x[:, i:i + rng.integers(1, 604)]
        pieces.extend(stream.push(record, i, block))
        i += block.shape[1]
    reference = [(f.available_at, f.anchor) for f in full]
    if not full or reference != [(f.available_at, f.anchor) for f in pieces]:
        raise ValueError("Block-dependent anchors or clocks")
    a = np.stack([f.features for f in full])
    b = np.stack([f.features for f in pieces])
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    altered = x.copy()
    altered[:, cut:] *= -40
    changed = kind(record, **config).push(record, 0, altered)
    early = [r for r in reference if r[0] <= cut]
    if not early or early != [(f.available_at, f.anchor) for f in changed if f.available_at <= cut]:
        raise ValueError("Suffix affected prior decision clocks")
    np.testing.assert_array_equal(a[:len(early)], np.stack([f.features for f in changed[:len(early)]]))
    return full, {"frames": len(full), "prefix": len(early),
                  "max_block_difference": float(np.max(np.abs(a - b)))}


def _read(record, seconds):
    blocks = chbmit.iter_chbmit_blocks(chbmit.DEFAULT_ROOT / record)
    return np.concatenate(list(islice(blocks, seconds)), axis=1)


def check():
    """Exercise a reversed MLII channel and separate training and test EEG subjects."""
    report = {}
    ecg = wfdb.read_record(str(mitbih.DEFAULT_ROOT / "114"), layout="uniform")
    channel = mlii_index(ecg.sig_name, ecg.units, ecg.fs)
    _, report["ecg"] = check_stream(
        ECGStream, dict(fs=360, lead="MLII", unit="mV"), "114",
        ecg.p_signal[:, channel][None], 325000)

    config = dict(fs=256, channels=chbmit.COMMON_18_CHANNELS, unit="uV")
    source = "chb01/chb01_03.edf"
    train, report["eeg"] = check_stream(
        EEGStream, config, source, _read(source, 3100), 1600 * 256)
    annotations = chbmit.parse_summary(chbmit.DEFAULT_ROOT / "chb01/chb01-summary.txt")
    labels = chbmit.CHBMITDataset(use_cache=False).window_labels(
        len(train), annotations[Path(source).name])
    model = EEGDetector(train, labels, ["chb01"] * len(train), threshold=.5)
    test = "chb02/chb02_16.edf"
    x = _read(test, 180)
    model.reset(test, **config)
    first = model.push(test, 0, x)
    x[:, 256 * 120:] *= 30
    model.reset(test, **config)
    second, times = [], []
    for i in range(0, x.shape[1], 256):
        start = perf_counter()
        batch = model.push(test, i, x[:, i:i + 256])
        if batch:
            times.append((perf_counter() - start) * 1000)
        second.extend(batch)

    def alerts(rows):
        return [(r.notification, r.warning, r.available_at) for r in rows[:30]]

    if len(first) != 45 or len(second) != 45 or alerts(first) != alerts(second):
        raise ValueError("Suffix or block size changed issued notifications")
    a = np.array([d.score for d in first[:30]])
    b = np.array([d.score for d in second[:30]])
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    report["live"] = {"prefix": len(a), "max_score_difference": float(np.max(np.abs(a - b))),
                      "emitting_push_ms_p50_p95": np.percentile(times, [50, 95]).tolist()}
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(check(), indent=2, allow_nan=False))
