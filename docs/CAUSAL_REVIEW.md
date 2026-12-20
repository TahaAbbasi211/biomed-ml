# Part 4 · Causal replay review

[Signal contract](CAUSAL_SIGNALS.md) · [Review measurements](causal_review_summary.json) · [Primary replay](causal_replay_summary.json)

**The research implementation passed the replay checks.** It remains sensitive
to low amplitude, noise and flat channels. A paced software trial cannot
establish device latency or suitability for clinical monitoring. This review
kept the original filters, thresholds, refractory interval and feature definitions.

## ECG error analysis

Replayed the 22 MIT-BIH DS1 recordings in 36-sample blocks and rebuilt the
energy trace separately with one forward pass per record. All 49,531 candidate
anchors and confirmation times agreed. Each record reproduced the earlier
counts. Reference annotations entered the error analysis only after detection.

The original ±150 ms matching rule paired 49,306 of 51,021 references. At
±100 and ±75 ms the counts were 49,295 and 49,275 respectively. Increasing
the permitted timing error from 75 to 150 ms accounts for only 31 extra matches.

| Reference group | References | Missed | Localization sensitivity |
|---|---:|---:|---:|
| N | 45,866 | 803 | 98.25% |
| S | 944 | 74 | 92.16% |
| V | 3,788 | 827 | 78.17% |
| F | 415 | 8 | 98.07% |
| Q | 8 | 3 | 62.50% |

These are detector results stratified by reference label. There was no
arrhythmia classifier. Q has only eight examples. The lower V sensitivity
means that evaluating a future classifier only on successfully localized
beats could substantially overstate its end-to-end coverage.

For each of 1,715 misses, assign the furthest stage reached by any candidate
anchor within 54 samples of the reference. No missed reference competed for
an emitted anchor. In 98 cases at least one nearby candidate passed the
energy gate but was rejected by the refractory rule. Another 1,606 had
nearby candidate anchors only before the energy gate. Ten had no nearby
anchor and one was before the first eligible anchor. Multiple candidates
can exist near a beat. This diagnostic cannot establish which underlying
deflection represents a heartbeat or why its energy was low.

- The three high-miss recordings examined in the initial review accounted for
  1,253 misses. Of these, 1,249 had no nearby candidate above the gate.
  Their individual missed counts were 623, 371 and 259. The latter two
  included 342 and 257 V references respectively.
- Two other recordings accounted for 208 of 225 unmatched candidates. The
  first contributed 109 extras and 94 of the 98 refractory misses. The
  second contributed 99 extras. Across DS1, 120 extra anchors were more
  than 150 and at most 300 ms from the nearest reference. The other 105
  were farther than 300 ms. These patterns warrant separate waveform
  review before modifying any detector setting.

## Frequency response and initialization

The review evaluates the implemented linear cascades at the source rate.
Group delay uses a central phase difference at ±0.0001 Hz. The step
measurement starts at zero state and finds the first time after the last
excursion at or above 1% of the absolute peak in a 12 s response.

| Cascade | Group delay at 1 Hz | At 10 Hz | Step settling |
|---|---:|---:|---:|
| EEG bandpass and anti-alias FIR | 315.78 ms | 130.38 ms | 3.102 s |
| ECG wideband | 195.07 ms | 9.59 ms | 2.989 s |
| ECG wideband and QRS bandpass | 229.46 ms | 42.60 ms | 0.433 s |

The sampled EEG cascade had a maximum gain of −94.60 dB from 64 to
128 Hz on an 8,193-point grid. Its gain near both 0.5 and 40 Hz was
about −3.01 dB. The QRS cascade attenuates 1 Hz by about 33.44 dB.
Group delay at strongly attenuated frequencies has limited practical meaning.
Energy smoothing, peak confirmation and warning persistence are nonlinear
or stateful downstream operations. Do not add filter delay again to observed
event latency. Actual startup initializes the first filter from the first
sample. A step test is a transient diagnostic, not validation of the full
warm-up duration for all electrode or rhythm conditions.

## Timing controls

### ECG · simulated packet arrivals

For each of 397,232 blocks, use its source-clock end as the time of arrival.
A serial consumer finishes at the later of arrival and previous completion
plus measured push duration. Compute the difference from each matched
reference to the finish of the actual block that emitted its candidate.
This preserves dependencies between waiting, confirmation and service time.
The median was **108.46 ms**, p95 **161.26 ms** and p99 **172.36 ms**.
No simulated finish exceeded its own arrival by more than 100 ms.
The primary replay's median of 66.67 ms describes signal confirmation alone.
This accelerated simulation excludes acquisition, transport and OS wake-up jitter.

### EEG · wall-clock packet arrivals

Use the two-patient numerical control from the prefix test with the same
fixed 0.50 threshold. Preload the input and feed the first 120 seconds for
context. Release the next 96 seconds on a monotonic wall clock in 384 packets
of 64 samples (250 ms). All 24 decisions agreed with the single-pass
reference in clock and warning state. Scores agreed within 1e-10.

| Time component | Median | p95 | p99 |
|---|---:|---:|---:|
| Processing call | 0.80 ms | 4.90 ms | 8.86 ms |
| Scheduled packet end to return | 1.25 ms | 5.23 ms | 9.25 ms |

The largest scheduled-end lag was 10.03 ms. No packet exceeded 250 ms.
The only notification returned **14.009 s** after the annotated onset.
The signal rule required 14 s in this example. Another 8.92 ms covered
wake-up and computation. The first run also emitted one notification,
with 11.45 ms software lag. The alert timing sample size is one. Packet
percentiles describe all calls, including those without decisions. There
was no hardware acquisition, network transfer, UI delivery or sustained
load test. This control is separate from the ten-patient performance study.

## Stress tests

Use one 240 s EEG control excerpt, modifying seconds 128–160. The unmodified
run produced one notification and 18 warning frames out of 60. Independent
Gaussian noise with 50 µV standard deviation across channels or a fivefold
gain increase on the first channel produced two notifications each. Zeroing
that channel shifted the score by up to 0.856. Zeroing every channel shifted
it by up to 1.000. These finite-valued disturbances can still produce scores.
The pipeline has no validated signal-quality abstention policy. The gap
control rejected the discontinuity, then reset and returned only 52 decisions.

For ECG, use a 60 s synthetic 1 Hz pulse train with a 20 s middle challenge.
The clean control matched all 60 pulses. Independent Gaussian noise with
0.3 mV standard deviation produced 59 matches and one extra. A flat signal
or tenfold gain reduction in the challenge interval yielded 40 matches.
An explicit gap and restart preserved all 40 observable pulses. Both noise
controls used seed 42. These are engineering challenges on limited inputs.

## Paired EEG comparison

Reused original grouped fold decisions. Verified patient membership, inner
splits, thresholds, recording exposure, event boundaries, notification
timing and aggregate counts. No test-set tuning was performed. Changes below
are **causal minus offline**, averaging patients equally. Resample ten whole
patients with replacement 2,000 times, seed 42. Intervals are empirical 95%
percentiles conditional on the fitted predictions.

| Change | Fixed 0.50 | Nested selection |
|---|---:|---:|
| Sensitivity, percentage points | −5 (−15, 0) | +5 (0, 15) |
| False notifications/h | −0.762 (−2.756, 0.967) | −0.511 (−1.267, 0.033) |
| Time in warning, percentage points | −0.299 (−3.265, 2.039) | +0.183 (−0.128, 0.694) |
| Delay on shared detections, seconds | −0.25 (−0.86, 0) | −1.33 (−9, 5.5) |

At the fixed threshold, 14 events were detected by both, one only offline
and six by neither. At the nested threshold, ten were detected by both,
one only in the causal path and ten by neither. Delay changes first average
only common detections within a patient, then eligible patients (eight
fixed, six nested). One nested bootstrap draw lacked a common detection.
Pooled medians involve different detection sets. Training sets overlap,
and there is no independent external replication. No policy is selected
from these results.

## Reproduce

Use the [Part 3](CHBMIT_EVENTS.md#reproduce-locally) and
[Part 4](CAUSAL_SIGNALS.md#reproduce) runs with the verified Part 2 pilot.
For the original aggregate comparison the input reports must match the
recorded estimates. Different numerical results require their own review.

```powershell
$pilot = 'outputs/part2/pilot-1797696565477'
$qc = 'outputs/part2/qc-1797706515644/result'
$old = 'outputs/part3/run-1797708364399/paired'
$new = 'outputs/part4/run-1797711129587/replay'
python scripts/review_causal.py --offline $old --causal $new --quality $qc --plan "$pilot/plan.json" --output outputs/part4/review-01
python -m pytest -q -rs tests/test_streaming.py tests/test_causal_review.py tests/test_chbmit.py
```

Choose a fresh output directory and keep the machine idle during the paced
segment. Exact timings vary. Keep individual recording counts and fold
timelines local. Only the aggregate review is included in the repository.
