# CHB-MIT offline seizure event pilot

[Aggregate results](chbmit_events_summary.json) · [False alarms, misses and timing sensitivity](CHBMIT_EVENT_REVIEW.md) · [Timeline contract](CHBMIT_QUALITY.md) · [Frozen cohort](CHBMIT_INVENTORY.md) · [Artifact review](CHBMIT_ARTIFACTS.md)

**None of the five candidate thresholds met the exploratory alarm budget in
any of the ten inner evaluations.** The fallback reduced the number of false
notifications from 563 to 68 while the number of detected seizures fell
from 15 to 10. Four of ten patients had no detections with that policy.
These findings describe a selected, discontinuous, retrospective pilot.

The [causal pilot](CAUSAL_SIGNALS.md) refits the same classifier family
on forward-filtered signals. The results on this page remain offline.

## Exposure and eligibility

The frozen cohort includes two seizure-bearing files and one declared-zero
file per person. The 21 events span 1,452 seconds. All 42 marker boundaries
agree across the two Part 2 annotation sources. Declared-zero status relies
on the source annotations. There was no clinical readjudication.

The evaluator checks the pinned plan, the independently retained QC digest,
the linked feature summary, both archives per recording, identities, feature
order, grid, labels, case clocks and event coordinates. It uses every one of
the 26,346 four-second rows, including 115 guard rows and 7,118 flagged rows.
These categories can overlap. Flags, annotations and identity fields are
excluded from model inputs. No negative sampling occurs. The historical
[4,037-window experiment](CHBMIT.md) has a different population and denominator.

- 105,396 file seconds minus 12 seconds of partial tails give 105,384 scored
  seconds (29 h 16 min 24 s). An event crossing a coverage boundary is an error.
- 20 between-file gaps total 973,578 seconds and contribute zero exposure.
  Reset the detector at every recording start. No prediction spans files.
- All sample coordinates are record-relative integers at 256 Hz. The
  52 features per row were computed from offline filtered EEG at 128 Hz.
  The filter uses future signal. Reported delay is nominal and excludes
  computation and device latency. Streaming performance remains unknown.

## Frozen evaluation rules

1. Hold out each person once with all three recordings. Use the existing
   standard scaler and balanced logistic regression with 1,000 maximum
   iterations. Fit both from scratch on the other nine patients. Include
   all labeled training rows, excluding guards only during fitting.
2. Within each outer training set, hold out each of the nine patients in
   turn and refit on the remaining eight. Reuse these inner scores across
   the five thresholds 0.50, 0.70, 0.85, 0.95 and 0.99. This gives 90 inner
   and ten outer fits. No shared global prediction matrix enters selection.
3. Among thresholds with patient-mean false alarms per hour at most one,
   maximize patient-mean sensitivity, then prefer fewer false alarms per
   hour and then the higher threshold. If none qualify, minimize the rate,
   then maximize sensitivity and then threshold. This budget is an
   exploratory design choice without clinical validation. The smallest
   achievable inner rates ranged from 1.073 to 2.775 per hour. All ten
   folds used the fallback and chose 0.99. The identical outer scores also
   support the fixed 0.50 reference. Thresholds apply to model scores with
   class balancing. They carry no calibrated risk interpretation.
4. Trigger at the end of the second consecutive score at or above threshold.
   Issue one notification per run. Clear at the end of the first below-threshold
   window or at scored file end. Suppress a new notification at the exact
   coverage cutoff. No preictal credit, postictal collar or refractory period.
5. The first notification onset inside each half-open seizure interval
   `[start, end)` detects it. Later notifications there are duplicates.
   Every other onset is false. A warning that started before the seizure
   earns no detection merely by persisting. An onset exactly at the annotated
   start receives zero delay under this timestamp convention. Log misses
   explicitly. Delay refers only to the first matched onset per detected event.

## Held-out results

| Pooled quantity | Fixed 0.50 | Nested selection |
|---|---:|---:|
| Detected / missed | 15 / 6 | 10 / 11 |
| Event sensitivity | 71.43% | 47.62% |
| All notifications | 587 | 82 |
| Duplicate notifications | 9 | 4 |
| False notifications | 563 | 68 |
| False per scored hour | 19.233 | 2.323 |
| False per 24 scored hours | 461.58 | 55.75 |
| Seconds in warning | 11,076 | 1,108 |
| Fraction in warning | 10.51% | 1.05% |
| Median delay among detections | 10 s | 23.5 s |
| Mean delay among detections | 13.33 s | 29.8 s |
| Patients with any detection | 8 / 10 | 6 / 10 |
| False alarms on 10 declared-zero files | 150 | 17 |
| False per hour on those 10.0044 hours | 14.993 | 1.699 |

Rates use all scored time, including ictal and warning time. The 24-hour
figure scales the hourly rate by 24. No individual contributed a continuous
day. A single patient accounted for 41 of the 68 false alarms under the
nested policy. Counts reconcile as detections plus duplicates plus false
alarms. Duration in warning sums non-overlapping active intervals.

## Patient-level uncertainty

Resample ten patients with replacement 2,000 times using seed 42. Each draw
keeps all records, events and exposure for each sampled patient, including
multiplicity. Recompute pooled ratios and equal-patient means separately.
The intervals below are empirical 2.5th and 97.5th percentiles. Paired
changes use the same patient draw for both policies.

| Equal-patient estimate (95% interval) | Fixed | Nested | Nested minus fixed |
|---|---:|---:|---:|
| Sensitivity (%) | 73.33 (46.67, 100) | 50.00 (25, 80) | −23.33 pp (−53.33, 3.37) |
| False per hour | 20.10 (8.46, 33.37) | 2.31 (0.35, 5.18) | −17.79 (−30.15, −7.46) |
| Time in warning (%) | 10.90 (2.72, 21.26) | 1.06 (0.19, 2.27) | −9.83 pp (−19.06, −2.46) |

The pooled sensitivity intervals are 45.45–100% and 20.83–76.19%.
Latency applies to different detection sets. One nested bootstrap draw
had no detection and no defined latency. The JSON reports valid draw counts
and uses null for undefined statistics. No paired latency effect is inferred.
The paired analysis was added after inspecting the initial point estimates.

Training populations overlap across folds. Intervals condition on the
existing out-of-fold predictions and omit refitting variability. Ten
selected patients provide limited precision. Seizure enrichment and the
small background sample constrain generalization to routine monitoring.
No external validation, significance test or clinical threshold is claimed.

## Reproduce locally

Use an existing [verified Part 2 extraction and quality run](CHBMIT_QUALITY.md).
Supply the QC hash saved at trusted generation time. For a fresh Part 2 run
use its own independently saved digest. The feature summary includes runtime.

```powershell
$pilot = 'outputs/part2/pilot-1797696565477'
$qc = 'outputs/part2/qc-1797706515644/result'
$digest = '130101f6ef1e1e6ce781bf37139bac3d0c259f4ea580c46245698b39071053f2'
$out = 'outputs/part3/replay-01'
python scripts/eval_chbmit_events.py --pilot $pilot --quality $qc --quality-sha256 $digest --output $out
python scripts/plot_chbmit_events.py $out
python -m pytest -q -rs tests/test_seizure_events.py tests/test_chbmit_events.py
```

Choose a new directory for each run. Keep `folds.json`, the per-record
score archives and `patients.png` local. The fold audit includes inner
membership, candidate scores, selected thresholds, held-out summaries,
notification intervals, matches and every missed seizure. Only aggregate
`summary.json` is suitable for the public report. Two local runs reproduced
all window scores, fold decisions and event counts. A separate sequential
replay reconciled all warning boundaries and first detections with the QC
intervals. The second evaluation took 91.61 seconds on CPU.
