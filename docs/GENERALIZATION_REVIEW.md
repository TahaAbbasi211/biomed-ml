# Part 5 · Cross-patient review

[Original study](GENERALIZATION.md) · [Review protocol](GENERALIZATION_REVIEW_PROTOCOL.md) · [Aggregate measurements](generalization_review_summary.json)

**Decision.** Retain all comparisons for research. Keep the existing operating
defaults unchanged. The new EEG rule recovered events but exceeded the alert
budget. The ECG changes improved pooled ventricular recall while reducing
four-class macro-F1 for more than half of the people. Neither result supports
deployment or confirms generalization outside these development subjects.

The amendments were specified after seeing the original errors. We reused
the same ten CHB-MIT participants and 22 MIT-BIH DS1 participants. The EEG
review used recorded out-of-fold predictions without retraining. The ECG
review required fresh training because candidate history changed. No DS2
or DS2_STRICT results informed these comparisons. All intervals below use
2,000 paired or clustered patient draws with seed 42, conditional on fitted
predictions. They omit retraining variability and multiplicity correction.

## EEG · Two distinct changes

A mean false-alarm constraint alone permitted zero detections in inner
validation. For the **floor** analysis, require 50% patient-mean sensitivity
on the inner folds before evaluating the original budget. All 30 outer
model-fold combinations had an eligible threshold. Only one fold per model
could also meet the budget. The remaining selections explicitly report a
budget violation. No outer scores, labels or QC decisions enter selection.

The **adaptive** comparison instead uses 0.50 until 75 preceding scores
exist, then requires both a score of at least 0.50 and a strict exceedance
of the prior five-minute 95th percentile. Include all prior scores and reset
at each file. No model parameters change. High decisions are binary flags.
The two-frame alert rule, full 29.27 hours of exposure and the matching
clock remain unchanged. An onset during an existing warning does not count
as a new detection. Suppressing a high frame can end an earlier warning and
enable a new onset later, so fewer high frames can yield more detections.

| Model | Policy | Events / 21 | False | False/h | Median delay | Warning time |
|---|---|---:|---:|---:|---:|---:|
| Logistic | Floor | 11 | 53 | 1.81 | 22 s | 1.28% |
| Logistic | Adaptive | 16 | 152 | 5.19 | 11 s | 2.01% |
| Tree | Original nested | 2 | 126 | 4.30 | 14.5 s | 1.70% |
| Tree | Original fixed 0.50 | 18 | 212 | 7.24 | 12 s | 6.90% |
| Tree | Floor | 11 | 212 | 7.24 | 14 s | 3.12% |
| Tree | Adaptive | 20 | 80 | 2.73 | 13.5 s | 1.48% |
| Past context | Floor | 14 | 79 | 2.70 | 25 s | 1.80% |
| Past context | Adaptive | 19 | 163 | 5.57 | 16 s | 1.67% |

The adaptive tree reached 95.24% pooled sensitivity (conditional interval
85–100%) and 95% equal-patient sensitivity. The pooled false rate interval
was 0.87–5.54/h. Five patients exceeded one false alarm/h and the maximum
was 12.66/h. Of 80 false alarms, 29 occurred in seizure-free files.
The paired patient-mean change versus the original nested tree was +85
percentage points in sensitivity and −1.37 false alarms/h (interval −8.03
to +2.69/h). The latter does not establish a reliable rate reduction.
Delay comparisons condition on different detected events.

### Error inspection

QC coincidence means at least one flag in either triggering frame. A flag
does not establish an artifact as the cause. No score was censored.

- **chb05** accounted for all 126 original nested tree false alarms. Of
  those, 97 coincided with flags and 96 with step flags. The adaptive tree
  retained both detections with 38 false alarms, 29 flagged. This patient
  still contributed nearly half of the adaptive tree's false alarms.
- **chb19** contributed 64 of 77 original nested past-context false alarms.
  Only 14 of those 64 coincided with flags. The adaptive version of that
  same model had 27 false alarms and detected both events. QC alone would
  leave considerable burden.
- **chb18** had two low-scoring events under the original 0.99 tree gate.
  The adaptive tree detected the 50-second event but missed the 30-second
  event. The latter had seven eligible decision times, a peak tree score
  of 0.0569 and no flags in its eight overlapping frames. The original
  low RMS finding cannot explain the miss on its own.
- **chb22** went from zero to two tree detections with four false alarms
  versus the original nested policy. The original fixed tree also detected
  both, with nine false alarms.

## ECG · Rebuilt candidate histories

Switching the energy gate from 3.0 to 1.8 changes the RR sequence, extras and
16-candidate morphology reference. Recompute descriptors before matching
and train each 48-feature model on the other 21 people. Every held-out
candidate receives a probability vector. Apply the same four-class argmax
and, separately, double V's decision score only. No probability rescaling
or calibration fitting occurs. Misses penalize recall, extras penalize
precision, and Q remains outside the classification endpoint.

| Full pipeline | Original morphology | Lower gate | Lower gate + V cost |
|---|---:|---:|---:|
| Four-class macro-F1, pooled | .4140 | .4483 | .4525 |
| Four-class macro-F1, patient mean | .3858 | .3969 | .3928 |
| Three-class macro-F1, pooled | .5394 | .5661 | .5716 |
| V correct / 3,788 | 1,893 | 2,350 | 2,623 |
| V recall | 49.97% | 62.04% | 69.24% |
| V precision | 60.15% | 64.45% | 61.17% |
| S F1 | .1199 | .1142 | .1120 |
| F F1 | .0376 | .0949 | .0954 |
| Extra candidates | 225 | 683 | 683 |

The lower gate localized 3,689 V beats, leaving 99 localization misses.
Correctly classifying only 2,350 or 2,623 of those beats explains the
remaining end-to-end gap. For the nine recordings with at least 100 V
references, true V classifications rose from 1,755 to 2,181 and 2,450
of 3,554. In the largest contributor they rose from 249 to 589 and
715 of 992, including eight remaining localization misses. This subgroup
was defined for description and never entered model fitting.

Relative to the original morphology model, four-class macro-F1 rose in
10 of 22 people with the lower gate and nine with V weighting. The mean
paired changes were +.0110 (−.0180 to +.0440) and +.0070 (−.0319 to
+.0440). The patient-mean V recall change for weighting versus the original
was +10.13 points (+2.42 to +18.64) among 17 eligible people. This comparison
combines gate, history, training and decision changes. Only the two lower
gate arms isolate the effect of weighting. Their matched Brier, log loss
and ECE were identical (.1239, .5381 and .0437 on 50,357 beats). Matched
populations differ from the original 49,301 beats.

## Replay and integrity

Start with the [original preparation and comparison commands](GENERALIZATION.md#interpretation-and-reproducibility).
Use the original one-second directory, the same pilot and a new review path.
Keep the original archive fingerprint separately. A fresh run will have a
different digest because the files contain timings. Compute it after auditing
the original output and retain it before running the review.

```powershell
$review = "outputs/part5/" + [guid]::NewGuid().ToString()
$sha = python -c "from pathlib import Path; from scripts.review_eeg_generalization import archive_digest; print(archive_digest(Path(r'$p/primary')))"
python scripts/review_eeg_generalization.py @source --archive-sha256 $sha --original "$p/primary" --output "$review/eeg"
python scripts/review_ecg_generalization.py --original "$p/ecg" --output "$review/ecg"
python -m pytest -q -rs tests/test_generalization.py tests/test_generalization_review.py
```

The review scripts write only to new local directories. The aggregate JSON
combines their two summary objects with environment, protocol and original
summary provenance. Text digests normalize CRLF to LF. Archive fingerprints
use original bytes. The parent SHA refers to the working tree before commit.
On this CPU the EEG review took 3.89 seconds and the ECG review 162.83 seconds.

Original outer and inner memberships, aligned events and both prior policies
were checked before reporting. A separate sequential calculation reproduced
every alert onset and aggregate count for all 12 EEG comparisons, including
the empirical quantile by sorted interpolation. One-second ECG replay
reproduced all 51,045 lower-gate anchors from the ten-second run. Separately
matching annotations and reconstructing the error tables reproduced both
decision policies. No per-patient exports, raw scores or waveforms accompany
the public summaries.
