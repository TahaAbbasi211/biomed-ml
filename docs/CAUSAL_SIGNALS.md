# Part 4 · Causal EEG and ECG pilot

[Aggregate replay results](causal_replay_summary.json) · [Timing and error review](CAUSAL_REVIEW.md) · [Offline EEG protocol](CHBMIT_EVENTS.md) · [Historical ECG classification](ECG.md)

A forward-only signal path now supports record-local replay. The first
experiment uses the frozen 30-file CHB-MIT pilot and only MIT-BIH DS1.
Historical features, model bundles, cached arrays and Streamlit inputs retain
their offline meanings. Device integration and prospective validation are open.

## Clock and state contract

`biomed.streaming` takes physical values in channels-by-samples order. Call
`push(record, start, samples)` with a contiguous, zero-based original sample
offset. The exclusive `available_at` on a frame is the earliest input boundary
at which the result is defined. A result at boundary n may use samples 0
through n−1. A batch returned to an application is available only after the
whole input block arrives and processing finishes. Large input blocks add
waiting time even when decision timestamps are unchanged.

Use one instance per ongoing source. On a gap, reset at the true restart
offset. On a new file, start a new stream or reset after verifying the same
source configuration. Missing blocks, replayed samples, nonfinite values
and silent recording changes are rejected. Reset discards pending windows,
filter state, detector history and active warnings. No interpolation or
end padding occurs. Record IDs identify physiological context even when a
person contributes multiple recordings.

## EEG

- `EEGStream` expects the ordered 18 CHB derivations at 256 Hz in microvolts.
  `iter_chbmit_blocks` scales signed digital samples from a read-only EDF map,
  one EDF data record at a time by default. It checks channel order after
  mapping, physical units, sampling frequency, declared payload and ranges.
  Discontinuous EDF+D input needs separate gap handling and is rejected.
- A third-order Butterworth bandpass at 0.5–40 Hz runs once forward in
  second-order sections. Initialize from the first observed sample. A causal
  63-tap Kaiser FIR (beta 7.5, 52 Hz cutoff) precedes decimation by two.
  Keep odd source indices relative to each reset, including across odd chunks.
  The FIR delay is 31/256 s (121.09 ms). The IIR delay varies with frequency.
  No timestamps are shifted back to compensate.
- Emit 52 spatial and spectral features at the end of each nonoverlapping
  four-second window. Centering and spectral statistics use only that closed
  window. Flag the first window as warm-up after each reset. Include it in
  the experiment so exposure matches Part 3. This flag is a startup convention,
  not a measured settling guarantee. The first alert requires eight seconds.
- `EEGDetector` fits a fresh standard scaler and balanced logistic regression
  from allowed causal training frames. It rejects offline matrices, incompatible
  schemas, duplicate clocks and conflicting recording identities. Supply
  disjoint subjects and a threshold frozen on training data. Its live state
  emits once on the second consecutive high score and clears on a low score.
  The live adapter cannot know the end of a future recording. It can notify
  exactly at the final block boundary. The comparative benchmark uses the
  Part 3 cutoff convention and excludes an onset with zero remaining exposure.

### Using the raw-block adapter

```python
from biomed.datasets.chbmit import COMMON_18_CHANNELS, iter_chbmit_blocks
from biomed.streaming import EEGStream
from biomed.streaming_inference import EEGDetector

config = dict(fs=256, channels=COMMON_18_CHANNELS, unit="uV")

def extract_training_frames(record, path):
    stream = EEGStream(record, **config)
    for block in iter_chbmit_blocks(path):
        yield from stream.push(record, stream.next_sample, block)

def decisions(training_frames, labels, subjects, threshold, record, blocks):
    model = EEGDetector(training_frames, labels, subjects, threshold=threshold)
    model.reset(record, **config)
    offset = 0
    for block in blocks:
        yield from model.push(record, offset, block)
        offset += block.shape[1]
```

This example assumes contiguous blocks. Use source sequence numbers and an
explicit restart after a gap on a live transport. The application is responsible
for subject eligibility and correct physical units.

### Matched recording comparison

The replay verifies the frozen plan, quality digest and EDF hashes. It loads
the earlier feature archives for alignment checks and replaces every feature
matrix with raw-signal causal output before fitting. The [Part 3](CHBMIT_EVENTS.md)
subject splits, 90 inner and ten outer fits, two-window rule, timestamps and
eligibility are unchanged. Score all 26,346 windows including guards and all
30 warm-up frames. Total exposure is 105,384 seconds with 12 unscored tail
seconds. The five thresholds and one false alarm/h exploratory target remain
fixed. All ten inner selections chose 0.99. Nine needed the fallback.

| Signal path and policy | Detected / 21 | Misses | False alarms | False/h | Median delay | Time in warning |
|---|---:|---:|---:|---:|---:|---:|
| Offline fixed 0.50 | 15 | 6 | 563 | 19.23 | 10 s | 10.51% |
| Causal fixed 0.50 | 14 | 7 | 545 | 18.62 | 11 s | 10.49% |
| Offline nested | 10 | 11 | 68 | 2.32 | 23.5 s | 1.05% |
| Causal nested | 11 | 10 | 53 | 1.81 | 22 s | 1.24% |

Pooled causal sensitivity was 66.67% at 0.50 and 52.38% with inner selection.
The conditional 95% patient-bootstrap intervals were 41.67–90.01% and
26.09–80.00% (2,000 draws, seed 42). Equal-patient sensitivity was 68.33%
and 55.00%. Median event delay refers only to matched events. Device and
transport delay are excluded. Both filtering and fitted parameters changed.
The reused ten-patient pilot cannot establish superiority or external validity.

## ECG

`ECGStream(record, fs=360, lead="MLII", unit="mV")` accepts one channel.
The replay resolves the actual MLII index, including reversed record 114,
and rejects missing or ambiguous leads, other units and unsupported rates.

1. Apply a forward third-order 0.5–40 Hz Butterworth filter. Run a second-order
   5–18 Hz detector bandpass on that output. Square and exponentially smooth
   with fast and slow update coefficients 0.06 and 0.002.
2. Confirm a local fast-energy maximum on the first non-increasing sample.
   Require energy above both 0.001 and three times the current slow baseline.
   Search the last 65 wideband samples for the largest absolute deflection.
   Reject anchors closer than 83 samples to the last accepted anchor.
   These settings are exploratory engineering defaults.
3. Require at least 155 observed samples from reset. The anchor estimates
   location. The current boundary reports confirmation. The descriptor uses
   90 samples before the anchor plus the anchor itself. Its four morphology
   values are anchor amplitude, range, RMS and maximum absolute first difference.
   The rhythm values are previous RR, the median of up to eight earlier RR
   intervals and the prior history count. Missing RR values use zero with
   explicit startup flags for the first two candidates. No next RR, record
   median, reference annotation or full-record template enters the stream.
4. The stream retains bounded filter, rhythm and signal state. The offline
   harness reads one WFDB file at a time and sends 36 samples per call.
   Only after replay does it read the reference annotations. Match anchors
   one-to-one in chronological order within ±54 samples (150 ms) against all
   symbols in the repository beat map, including mapped Q beats and boundary
   beats. This differs from the 50,969 usable classification rows.

### DS1 localization results

Across 22 recordings and 14,300,000 samples, 49,306 of 51,021 references
matched 49,531 candidates. There were 1,715 misses and 225 unmatched candidates.
Sensitivity was 96.64% and precision was 99.55%. The lowest recording-level
sensitivity was about 79%. This is a development-set detector evaluation.
There is no causal arrhythmia classifier or DS2 evaluation in this stage.

Median absolute anchor error was 8.33 ms. The 5th, 50th and 95th percentiles
of signed confirmation time relative to the reference were 30.56, 66.67 and
77.78 ms. Matching permits early detections. In 100 ms input blocks the extra
buffer wait for all candidates had median 47.22 ms and p95 94.44 ms.
These are different distributions. Their percentiles cannot be added to
obtain end-to-end latency.

## Checks and CPU measurements

- Compare variable blocks of 1–603 samples against a single forward pass.
  Record 114 yielded 1,877 identical candidates. A 3,100-second EEG excerpt
  yielded 775 aligned frames with maximum absolute difference 2.67e-15.
  Multiplying the suffix by −40 left all 865 earlier ECG candidates and 400
  earlier EEG frames exactly unchanged.
- Fit a numerical control on one training recording and score 180 seconds
  from another patient. Change the last 60 seconds and replay in one-second
  blocks. All first 30 alert decisions agreed, with maximum score difference
  2.29e-16. This control estimates numerical consistency only.
- CPU replay took 188.47 s for DS1 and 578.86 s for the EEG pilot including
  validation and grouped fitting. Median and p95 push times were 0.41/0.89 ms
  for ECG and 9.95/17.35 ms for EEG blocks emitting frames. In the separate
  scoring control they were 12.31/18.52 ms including EEG inference. These are
  local timings excluding acquisition and file reads inside the push timer.
  No scheduling, throughput or clinical latency guarantee follows.
- Synthetic tests cover individual samples, resets, startup, alias attenuation,
  a future impulse, malformed inputs, lead identity and independent matching.
  No previously trained bundle was reused. The Streamlit demo remains offline.

## Reproduce

Use the verified Part 2 source files, background directory, feature shards
and independently retained QC digest. Choose a new output directory.

```powershell
$pilot = 'outputs/part2/pilot-1797696565477'
$qc = 'outputs/part2/qc-1797706515644/result'
$digest = '130101f6ef1e1e6ce781bf37139bac3d0c259f4ea580c46245698b39071053f2'
python scripts/replay_causal.py --pilot $pilot --quality $qc --quality-sha256 $digest --output outputs/part4/replay-01
python scripts/check_causal_prefix.py
python -m pytest -q -rs tests/test_streaming.py tests/test_chbmit.py
```

Keep record and fold results local. The aggregate JSON combines the replay
summary with the independent check under `prefix_checks`. No source data,
individual signal traces or per-record predictions are published.
