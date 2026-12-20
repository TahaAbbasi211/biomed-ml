# Part 6 · Patient-level evidence for EEG and ECG

[Analysis plan](STATISTICAL_PROTOCOL.md) · [Statistical review](STATISTICAL_REVIEW.md) · [Aggregate results](patient_statistics_summary.json) · [Part 5 study](GENERALIZATION.md) · [Part 5 review](GENERALIZATION_REVIEW.md)

**The strongest practical EEG result was a reduction in alarm burden.**
The adaptive tree detected two more seizures than the fixed tree, but both
additional detections came from the same person. On ECG, increasing the V
decision weight improved pooled ventricular recall at the cost of precision.
The data do not establish that any model generalizes better in a new cohort.

These are exploratory measurements on known development cases. The Part 6
family was recorded before running this analysis and after seeing Part 5.
The study uses ten CHB-MIT participants (21 events, 105,384 seconds) and
22 MIT-BIH DS1 people (51,013 N/S/V/F references). No DS2, DS2_STRICT,
external cases or additional threshold search were used.

![Paired effects and percentile intervals with equal patient weighting and pooled counts](patient_effects.png)

## Primary comparisons

Changes are candidate minus comparator. Sensitivity and recall changes are
in percentage points (pp). Negative false-alarm changes favor the candidate.
Intervals here are nominal, unadjusted 95% paired percentile intervals. Each eligible
person has equal weight. The last two columns give nominal two-sided sign-flip
results and the [amended eight-slot Holm calculation](STATISTICAL_REVIEW_PROTOCOL.md).

| Candidate vs comparator | Endpoint | People | Change | 95% interval | Nominal p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| Adaptive vs fixed tree | Sensitivity, pp | 10 | +10.00 | 0.00 to +30.00 | 1.0000 | 1.0000 |
| Adaptive vs fixed tree | False/h | 10 | −4.505 | −12.266 to −0.133 | .1094 | .7656 |
| Adaptive tree vs adaptive logistic | Sensitivity, pp | 10 | +16.67 | 0.00 to +33.33 | .2500 | 1.0000 |
| Adaptive tree vs adaptive logistic | False/h | 10 | −2.485 | −4.170 to −1.100 | .0117 | .0938 |
| Lower vs original gate | Four-class macro-F1 | 22 | +.0110 | −.0185 to +.0428 | .5144 | 1.0000 |
| Lower vs original gate | V recall, pp | 17 | +5.40 | −4.09 to +14.17 | .2769 | 1.0000 |
| V weighting vs lower gate alone | Four-class macro-F1 | 22 | −.0040 | −.0229 to +.0095 | .7961 | 1.0000 |
| V weighting vs lower gate alone | V recall, pp | 17 | +4.73 | +1.96 to +8.12 | — | — |

**The last result is structurally constrained.** Doubling only V's
decision score on the same probabilities cannot remove an existing V
decision. Eleven patients gained recall and six tied. Independent sign
exchangeability fails for these gains. We withheld both p-values and
reserved the eighth slot with an input of one. None of the seven
adjusted values is below .05. The
family does not support a confirmatory claim. Shared training subjects,
post-hoc development choices, ties and small cohorts further limit inference.

The JSON also reports Bonferroni 99.375% marginal percentile intervals for
the eight primary effects. For example, the adaptive tree versus logistic
false-rate interval is −4.916 to −0.710/h, while the Holm sign-flip result
is .09375. Percentile intervals and tests of conditional sign symmetry use
different procedures and assumptions. Do not select the more favorable
answer. The review found substantial undercoverage in some simulations.
More draws cannot compensate for a small cohort.

## EEG · Why comparisons need common events

The adaptive and fixed tree rules used identical held-out scores. The
adaptive rule detected 20/21 versus 18/21. One person improved, nine tied.
Deleting one person at a time without retraining gives patient-average
sensitivity gains from zero to 11.11 pp. The adaptive tree reduced false
alarms in five people, increased them in two and tied in three. Pooled
false alerts/h fell from 7.24 to 2.73 and time in warning fell from 6.90%
to 1.48%. The original one-per-hour target remains unmet.

Use event keys containing the recording and both interval boundaries.
Among 18 common detections in nine people, mean delay rose by 0.22 s
with equal person weights (95% interval 0.00 to 0.67). The comparison
against adaptive logistic includes 16 common detections in nine people,
with a +0.22 s patient-mean difference (−1.75 to +1.80) and a zero
event-weighted difference. Misses remain in sensitivity. Conditional
delay cannot establish overall time to detection when events are missed.

## ECG · Who contributes to improvement?

Both gates used the 48-feature morphology model. Changing the gate also
changes training examples, rhythm and template state. Rebuild the 5 × 5
table including extra candidates and localization misses for every patient.
The last row captures extras, the last column misses. The four-class endpoint
excludes eight Q references. Reference support spans 22 patients for N,
16 for S, 17 for V and 10 for F. No class vanished from an entire pooled
bootstrap draw in this run. Individual patients often lack classes.

- The lower gate increased pooled four-class macro-F1 by .0343 and the
  patient mean by .0110. Ten patients improved and twelve declined. Pooled
  V recall rose by 12.06 pp versus 5.40 pp with equal patient weight.
- F F1 rose by .0573 pooled but fell by .0043 in the fixed-vocabulary
  patient mean. Only two people changed their F F1. Including an
  unsupported F class as zero can depress a person's macro score.
  Averaging only truth-supported classes changed the gate contrast to
  +.0108 (−.0240 to +.0465).
- With the lower gate held fixed, weighting V increased pooled recall
  from 62.04% to 69.24% while V precision fell from 64.45% to 61.17%.
  The pooled precision change was −3.28 pp (−6.24 to −1.59). Among
  19 people with defined precision in both arms the mean change was
  +0.12 pp (−3.11 to +5.39). This illustrates the influence of patient
  volume and changes in prediction counts. Weighting altered no probabilities.

## Repeated fits and feature controls

Each round held out each person once, pairing them with a different
excluded partner. Each pair shared one fit. Keep each recording's causal
history independent. Models used the Part 5 tree parameters with fixed
seed and early stopping disabled. The two decision rules per modality
shared the fit. Round values are patient means. The last column averages
each person's maximum minus minimum across three fits.

| Endpoint | Round 1 | Round 2 | Round 3 | Mean within-person range |
|---|---:|---:|---:|---:|
| EEG fixed sensitivity | 85.00% | 90.00% | 78.33% | 16.67 pp |
| EEG adaptive sensitivity | 90.00% | 90.00% | 88.33% | 11.67 pp |
| EEG fixed false/h | 7.29 | 9.07 | 8.99 | 2.47 |
| EEG adaptive false/h | 2.64 | 2.98 | 3.11 | 1.17 |
| ECG lower macro-F1 | .3781 | .3913 | .3777 | .0355 |
| ECG V-weighted macro-F1 | .3797 | .3906 | .3810 | .0320 |
| ECG lower V recall | 64.94% | 68.93% | 65.62% | 12.24 pp |
| ECG V-weighted V recall | 69.09% | 72.37% | 70.14% | 9.36 pp |

The adaptive tree's stable round means mask individual sensitivity ranges
up to 66.67 pp. The lower gate's four-class macro-F1 varied by up to
.1386 for one person. These are training-composition stress tests with
eight or twenty training people, one fewer than in Part 5. The 15 EEG
and 33 ECG fits do not constitute independent trials. No confidence interval
combining training and evaluation uncertainty is claimed.

In round one, jointly permute each named feature set five times in complete
blocks within the same recording. Fifteen EEG frames span one minute.
Sixteen ECG candidates span a variable duration. Keep the final incomplete
block fixed. Compute the mean within-person Brier loss increase, then
summarize across people.

| Feature set | Mean | Median |
|---|---:|---:|
| EEG log RMS and log line length | .01795 | .01573 |
| EEG relative band powers | .00613 | .00612 |
| ECG RR history and RR ratio | .07109 | .02275 |
| ECG normalized samples, residuals and shape RMS difference | .07827 | .06228 |

EEG uses positive-class squared error excluding guards. ECG uses summed
four-class squared error on matched classified beats. Score all inputs
before masking. These are model-reliance diagnostics on held-out features.
They do not estimate biological causation. The shuffling is offline and
can disrupt dependencies with other columns. Historical global permutations
remain unchanged.

## Methods and checks

Use separate seeded PCG64 streams for EEG and ECG. For each modality
draw 20,000 vectors of patient multiplicities from the uniform multinomial,
reusing each vector across both arms and all endpoints. Recompute pooled
metrics from additive counts. For patient means, retain the multiplicity
of every patient with defined values in both arms. Exclude draws with
zero valid patients and disclose the valid count. All primary estimates
had 20,000 valid draws. Class F1 with an empty denominator is zero by
the fixed-label convention. Undefined precision and recall remain missing.

Compute exact sign tails for the absolute sum of patient differences by
enumerating two halves and counting compatible pairs of sums. Ties count
as extreme. Zero differences cancel. Apply Holm in ascending order using
the running maximum of the remaining family size times each p-value,
capped at one. Only the eight primary patient contrasts enter the family.
Secondary metrics and pooled results are descriptive.

The analysis checks pinned Part 5 EEG and original ECG archive fingerprints,
fold identities, patient membership, alert timing, exposure and all pooled
error tables. DS1 candidate clocks are matched separately against the
same ordered annotation lists within 54 samples. A separate calculation
expanded the resampled patient lists for all eight comparisons and
enumerated the full sign patterns for the seven tested contrasts.
Both sets of 95% change intervals,
the nominal sign counts and Holm adjustments agreed. Repeating the fixed
analysis reproduced every contrast. No model selection used these results.

## Reproduction

Use the original local [Part 5](GENERALIZATION.md) and [review](GENERALIZATION_REVIEW.md)
archives, frozen pilot and MIT-BIH DS1. Exact file fingerprints include
timings. Recreated archives require a separate provenance review before
substitution. The report stores aggregate output only. Patient histories,
draw inputs and predictions remain local.

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$v = "outputs/part5/run-1797714807415"
$u = "outputs/part5/review-1797717662962"
$p = "outputs/part6/" + [guid]::NewGuid().ToString()
$pilot = "outputs/part2/pilot-1797696565477"
$qc = "outputs/part2/qc-1797706515644/result"
python scripts/analyse_patient_statistics.py --run $v --review $u --pilot $pilot --quality $qc --output "$p/paired"
python scripts/refit_patient_statistics.py eeg --pilot $pilot --quality $qc --quality-sha256 130101f6ef1e1e6ce781bf37139bac3d0c259f4ea580c46245698b39071053f2 --snapshot "$v/part4_grid" --snapshot-sha256 b4af2d9207032977ac80ed835d704e0287b9c14738b2583f4fd48a6004a32e69 --output "$p/eeg"
python scripts/refit_patient_statistics.py ecg --output "$p/ecg"
python scripts/simulate_patient_statistics.py --output "$p/sim"
python scripts/report_patient_statistics.py --paired "$p/paired" --eeg "$p/eeg" --ecg "$p/ecg" --simulation "$p/sim/simulation.json" --output "$p/report"
python -m pytest -q -rs tests/test_patient_statistics.py tests/test_statistical_review.py
```

The measured CPU runs used Python 3.12.10, one computational thread,
164.23 seconds for EEG refits and 117.34 seconds for ECG refits. The
Git SHA in the summary identifies the parent of the working changes.
