# Part 5 · Generalization to held-out patients

[Development protocol](GENERALIZATION_PROTOCOL.md) · [Aggregate measurements](generalization_summary.json) · [Part 4 signal contract](CAUSAL_SIGNALS.md)

The [subsequent review](GENERALIZATION_REVIEW.md) evaluates two new EEG
alert rules and refits the ECG classifier with a different detector.
This page preserves the original study and comparisons.

This is a development study on reused cohorts. Each prediction comes from a fit
that excluded the target person. Earlier pilot errors were known when the
hypotheses were written. No DS2, DS2_STRICT, target labels, unlabeled target
batch statistics or external data were used to choose parameters. The reference
and tree arms use fixed weights with record-local causal state. The past-context
arms add label-free, test-time feature adaptation. No arm updates model weights
during inference. These results do not identify a deployment model.

## What differs across patients?

For each held-out person and quantity, take the mean absolute gap between the
nine corresponding deciles and divide by the other patients' pooled IQR. Average
over dimensions with training IQR above 1e-12. Report undefined strata separately.
Large distances can reflect narrow training distributions, rare events, artifacts,
case mix or genuine variation. Distances are descriptive and dimensionless.
They measure marginal distributions and do not test equality of joint distributions.

Raw profiles use uninterrupted four-second blocks without overlap or padding.
After removing each channel mean, compute RMS, range, mean absolute first
difference and the ratio of 0.5–4 Hz to 0.5–40 Hz Hann-windowed FFT power
(inclusive endpoints, zero when total power is zero). Take the median across
the 18 EEG channels, or use MLII alone. Then compute the patient median.
These summaries are never fed into fitting or threshold selection.

| Quantity | EEG, 10 patients | ECG, 22 patients |
|---|---:|---:|
| Complete raw blocks | 26,346 | 9,922 |
| Range of patient median RMS | 13.26–47.76 µV | 0.176–0.570 mV |
| Range of patient median peak-to-peak amplitude | 83.61–337.97 µV | 1.350–4.335 mV |
| Range of patient median low-frequency power fraction | 0.552–0.805 | 0.116–0.735 |
| Median raw profile distance | 0.459 | 0.615 |

The sensors, units, rates and physiology differ. Interpret each comparison within
its own modality. Model-feature distances use the original 52 EEG or seven ECG
dimensions, first marginally and then conditioned on reference labels for
description only. Recordings contribute in proportion to their eligible rows in
the training distribution. Patient summaries weight each eligible person equally.

## ECG · Classification after causal detection

Each of 22 MIT-BIH DS1 people contributed one recording. The detector sees MLII
at 360 Hz. Its 49,531 candidates include 225 extras. The ±150 ms ordered matcher
reproduced the Part 4 counts in every recording. Five of the 49,306 matched beats
were Q. All eight Q references are outside the four-class endpoint. Train on
matched N/S/V/F only. Score every candidate. A miss adds one false negative to
the reference class and an extra adds one false positive to the predicted class.
The last row and column of the end-to-end tables in the JSON record these errors.

Each outer fit uses 21 people, 50 HistGradientBoosting iterations, 15 leaves,
natural frequencies, argmax and no internal validation. Compare the original
seven descriptors to 48 including relative RR, relative amplitude, 19 samples
through the anchor (median-centered and divided by range), 19 deviations from
the median of up to 16 previous candidates and their RMS. Use all prior
candidates regardless of later matching. First residuals are zero and missing
ratios default to one. Reset at every file. Features stop at the anchor but the
detector requires later confirmation as in Part 4.

| Endpoint, pooled | Reference | Past context |
|---|---:|---:|
| Matched macro-F1 N/S/V | 0.5018 | 0.5732 |
| Matched macro-F1 N/S/V/F | 0.3824 | 0.4395 |
| End-to-end macro-F1 N/S/V | 0.4793 | 0.5394 |
| End-to-end macro-F1 N/S/V/F | 0.3653 | 0.4140 |
| End-to-end F1 N / S / V / F | .9390 / .0375 / .4614 / .0235 | .9524 / .1199 / .5459 / .0376 |
| End-to-end V recall, 3,788 references | 51.06% | 49.97% |
| Matched Brier / log loss / ECE | .1574 / .6527 / .0595 | .1246 / .5303 / .0412 |

Four-class end-to-end macro-F1 increased for 16 patients, declined for five
and tied for one. The patient mean rose from 0.3304 to 0.3858 (paired change
+0.0554, conditional 95% interval +0.0237 to +0.0899). F1 is zero for a
class with neither predictions nor references. Undefined recall and precision
remain missing. S and F are still poorly recognized.

**V recall depends on the estimand.** The patient mean change was +13.69
percentage points among the 17 people with V references (interval +2.08 to
+28.44), while the pooled count fell from 1,934 to 1,893. One recording
contributed 992 V references, including 342 localization misses. Correct V
classifications there fell from 469 to 249, mostly shifting to N. Another
recording gained 99. Report both averages even when they disagree.

The median matched feature distance was 0.640 for N (22 subjects), 0.993
for S (15), 0.779 for V (17) and 2.985 for F (9). Prior RR contributed
strongly to F differences. The history count was often constant. Sparse
F support makes this especially uncertain. The exploratory correlations
of V distance with end-to-end V recall were −0.23 and +0.23.

**Separate detector experiment.** Lowering the energy multiplier from 3.0
to 1.8 increased localization from 49,306 to 50,362 of 51,021 references
and V localization from 2,961 to 3,689 of 3,788 (78.17% to 97.39%).
Extra candidates rose from 225 to 683. Precision fell from 99.55% to 98.66%.
These counts do not estimate classification under the alternative gate.
Changing candidate history also changes templates and RR. A combined
pipeline would require fresh training and independent evaluation.

## EEG · Event detection under distribution shift

Use the verified CHB-MIT pilot of 30 files from ten people, including one
declared seizure-free file per person. This is a selected, event-enriched
cohort. There are 21 events, 26,346 four-second frames and 29.27 scored
hours. Training and window calibration exclude 115 boundary guards. All
frames enter inference, including guards and first frames. The first alert
requires two consecutive high scores. The [event rules](CHBMIT_EVENTS.md)
use the onset at frame end and exclude notifications at the exposure cutoff.

The fixed reference uses a training-only standard scaler and balanced
logistic regression. Tree uses the same 52 inputs and balanced
HistGradientBoosting with 40 iterations, 15 leaves and no early stopping.
Past context appends deviations from the preceding 75 frames or all
available prior frames, initially zero, and repeats the logistic fit.
Every row including artifacts and guards enters this five-minute history.
Subject-specific labels never enter the update. Each recording starts empty.

For each held-out patient, inner leave-one-patient-out fits on eight of the
other nine patients score the ninth. Select among 0.50, 0.70, 0.85, 0.95
and 0.99 for best patient-mean sensitivity under one false alarm/hour on
average. Prefer fewer false alarms and then higher thresholds on ties.
If infeasible minimize the rate first. Refit on nine patients. Report
0.50 independently without changing the model or the selected policy.

| Model | Threshold policy | Detected / 21 | False | False/h | Warning time | Median delay |
|---|---|---:|---:|---:|---:|---:|
| Reference | 0.50 | 14 | 545 | 18.62 | 10.49% | 11 s |
| Tree | 0.50 | 18 | 212 | 7.24 | 6.90% | 12 s |
| Past context | 0.50 | 17 | 413 | 14.11 | 8.11% | 16 s |
| Reference | Inner selection | 11 | 53 | 1.81 | 1.24% | 22 s |
| Tree | Inner selection | 2 | 126 | 4.30 | 1.70% | 14.5 s |
| Past context | Inner selection | 13 | 77 | 2.63 | 1.75% | 25 s |

Delay is conditional on detection and differs in event composition. At 0.50
the tree improved patient-mean sensitivity by 16.67 percentage points
(paired interval 0 to 33.33) and reduced mean false alarms/h by 12.00
(interval 2.74 to 22.68). The models have different probability scales.
This comparison does not fix a common alarm burden.

**The threshold policy did not transfer.** In nine tree folds only 0.99
satisfied the inner budget and inner sensitivity there was zero. In the
remaining fold 0.85 achieved 0.91 false alarms/h internally but 41.97/h
on chb05, accounting for both detections and all 126 false alarms.
Eighty occurred in a seizure-free recording. A mean-rate constraint can
fail on an unseen individual and can accept a silent model.

The reference selected 0.99 throughout. Past context selected 0.99 nine
times and 0.95 once. Both needed the fallback in nine folds each. Equal-patient
nested sensitivity was 55.0% for the reference, 10.0% for the tree and 63.3%
for past context. The latter gained 8.33 points against the reference
(interval −10.00 to +25.04) with +0.81 false alarms/h (−2.89 to +5.23).
False alarms fell from 36 to six on chb05 but rose from 13 to 64 on chb19.
Across all ten event-free files, past context reduced false alarms from
15 to one. The total increased when all monitored time was included.

| Window metric on 26,231 eligible frames | Reference | Tree | Past context |
|---|---:|---:|---:|
| Brier | .1244 | .0652 | .0912 |
| Log loss | .4612 | .2248 | .4070 |
| ECE | .2011 | .1072 | .1278 |

Better aggregate probability scores did not ensure useful alert thresholds.
The median distance across 52 dimensions was 0.345 on background and
0.497 on ictal windows. The reference rank correlations of background
distance with false alarms/h and ictal distance with sensitivity under
inner selection were +0.20 and +0.15 respectively. Ten people and few
events per person limit the interpretation.

### Prespecified contrasts

| Measure | chb18 | chb22 |
|---|---:|---:|
| Event durations | 50, 30 s | 58, 74 s |
| Labeled ictal frames | 21 | 32 |
| Median raw RMS | 13.26 µV | 29.69 µV |
| Background / ictal feature distance | .387 / .531 | .621 / .494 |
| Median reference ictal score | .0122 | .9567 |
| Reference peak during each event at decision times | .2230, .0091 | .9984, .9999 |
| Nested detections, reference / tree / past | 0 / 0 / 0 | 2 / 0 / 1 |
| Fixed detections, reference / tree / past | 0 / 1 / 0 | 2 / 2 / 2 |

The low-amplitude recording group chb18 had large shifts in high-channel
ictal log RMS. The larger global background distance for chb22 coexisted
with successful reference detections. Shorter events, lower amplitude,
patient-specific morphology and signal quality remain possible contributors.
This comparison cannot separate these explanations. No patient-specific
threshold adjustment followed the review.

## Numerical control

The primary replay used one EDF second per push. All ten reference fold
audits, including inner candidate metrics, alarms and latencies, matched
Part 4 exactly. A second replay with 32-second input blocks and retraining
changed the feature matrix by at most 2.85e-14 in absolute value. The
reference scores differed by up to 0.01728. Fifteen windows changed sides
of 0.50 and three changed sides of 0.99. The nested reference retained 11
detections and 53 false alarms but its median detection delay rose from
22 to 25 seconds. The 32-second variant also buffers data longer. Its
window clock is useful for a numerical check only.

A controlled chb22 replay scored both feature grids with the same model
fitted on the one-second grid. Maximum score difference was 3.56e-15
or less with zero 0.99 crossings. Refitting on the other grid changed the
solver iteration count from 160 to 150 and one crossing changed. Both
refits reproduced their respective archived scores exactly. This isolates
sensitivity to refitting in this fold. It does not show dependence on
future samples or guarantee equal outcomes across hardware.

## Interpretation and reproducibility

Brier loss uses the positive-class squared error for EEG and the sum of
four squared errors per matched ECG beat. Log loss uses natural logs.
ECE uses ten equal-width bins on EEG positive probability or ECG top
confidence. These window and beat measures cannot establish calibration
of event probabilities. No recalibration was fitted. Paired intervals use
2,000 patient bootstrap draws with seed 42. They condition on existing
predictions, omit retraining variability and do not adjust for multiple
exploratory comparisons. Patient training sets overlap.

Use the verified [Part 2 pilot](CHBMIT_EVENTS.md) and its pinned quality
manifest, plus local WFDB DS1 records. Use a fresh directory for each run.
The snapshot manifest includes elapsed time. Supply the digest printed by
your own verified preparation run. In PowerShell from the repository root:

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$p = "outputs/part5/" + [guid]::NewGuid().ToString()
$pilot = "outputs/part2/pilot-1797696565477"
$qc = "outputs/part2/qc-1797706515644/result"
$digest = "130101f6ef1e1e6ce781bf37139bac3d0c259f4ea580c46245698b39071053f2"
$source = @("--pilot", $pilot, "--quality", $qc, "--quality-sha256", $digest)
python scripts/prepare_generalization.py @source --output "$p/part4_grid"
$sha = (Get-FileHash "$p/part4_grid/manifest.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python scripts/eval_generalization.py eeg @source --snapshot "$p/part4_grid" --snapshot-sha256 $sha --output "$p/primary"
python scripts/eval_generalization.py ecg --output "$p/ecg"
python scripts/profile_patient_signals.py --plan "$pilot/plan.json" --output "$p/raw"
python scripts/report_generalization.py --eeg "$p/primary" --ecg "$p/ecg" --raw "$p/raw" --output "$p/report"
python -m pytest -q -rs tests/test_generalization.py
```

For the secondary check repeat preparation with `--records-per-block 32`,
a separate output, its own digest and a fresh evaluation directory.
For example, with those paths named `features` and `eeg`, run

```powershell
python scripts/check_generalization_grid.py @source --primary "$p/primary" --secondary "$p/eeg" --grid "$p/part4_grid" --other-grid "$p/features"
```

All tree fold reports agreed across block sizes. The secondary past-context
run retained 13 nested detections but generated 78 false alarms instead of
77. At 0.50 its counts were 17 and 426 versus 17 and 413. Primary feature
preparation took 406 seconds and evaluation took 1,634 seconds for EEG and
193 seconds for ECG on the local CPU. The two replays overlapped in wall
time with one computational thread each. These timings describe this run.

Keep snapshots, candidate clocks, OOF scores, fold audits, the patient
CSVs and the chart local. The displayed aggregate is generated by the
report script. Its Git SHA identifies the parent of the working changes.
