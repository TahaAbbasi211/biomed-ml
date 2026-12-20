# Part 7 · Why the external models failed

[Locked pilot](EXTERNAL_PROTOCOL.md) · [Primary results](EXTERNAL_VALIDATION.md) · [Review plan](EXTERNAL_REVIEW_PROTOCOL.md) · [Diagnostic results](external_review_summary.json)

**The Siena model failed at the raw score gate. INCART errors on S and F
mainly arose after beat localization.** Repeated source-only fits reproduced
all 136 stored arrays. Neither finding justifies a new threshold on these
cases. This retrospective review localizes errors but cannot identify a
unique physiological cause or establish clinical safety.

## Siena EEG

Compare frozen Part 5 out-of-fold (OOF) scores on CHB-MIT with scores from
the complete source fit on Siena. Counts below are descriptive. Windows
are correlated, longer events receive more weight in pooled frame summaries
and local background may be shared by neighboring events.

| Diagnostic | CHB-MIT OOF | Siena |
|---|---:|---:|
| Events reaching raw .50 / adaptive gate / two consecutive highs inside | 20 / 20 / 20 of 21 | 0 / 0 / 0 of 4 |
| Events with a new alarm onset inside | 20/21 | 0/4 |
| Decisions at or above .50 inside the annotated interval | 249/364 | 0/63 |
| Entire four-second windows inside, at or above .50 | 252/349 | 0/61 |
| Median score for entire windows inside | .8720 | .0451 |
| Median score for nearby background | .0333 | .0317 |
| Median within-event difference from nearby background | +.6988 | +.0095 |

Decision times include seizure onset and exclude offset. An onset decision
can have four seconds of preceding background. A fully contained window
can end exactly at offset. These two sets need not be nested. Local
background uses complete frames up to 120 seconds on either side, excluding
overlap with any seizure. Subtract the local median from the median of
contained frames for each event before taking the median across events.

All four Siena contrasts were positive, but the largest was only .0457.
Raw scores never exceeded .4911 inside any seizure. Even checking decision
times from 20 seconds before onset through just before 20 seconds after
offset gave **0/103** scores reaching .50. This sensitivity check leaves
labels and exposure unchanged. The duration discrepancies in three EDFs
remain unexplained. Neither removing the past-score filter nor reducing
the persistence requirement alone could have rescued an event at this gate.

### Candidate explanations

| Median on fully contained windows | CHB-MIT | Siena |
|---|---:|---:|
| Mean log(1 + RMS) | 4.589 | 3.055 |
| Mean Hjorth mobility | .366 | .502 |
| Mean relative beta power | .060 | .105 |
| Spatial line-length ratio | 1.921 | 2.275 |

For each window, average log(1 + RMS in µV) across the 18 derivations.
The spatial ratio divides maximum channel line length by its median.
The highest Siena log amplitude (4.023) was below the CHB-MIT lower quartile
(4.191). Of 61 windows, 24 fell below the source first percentile and
12 exceeded the source 99th percentile for spatial line-length ratio.
This suggests less amplitude and more spatial concentration in these
events. No constant electrode windows occurred in 71,136 four-second
segments. There were 156 digital-limit samples among 145,686,528.
These checks do not exclude muscle or electrode artifacts. Acquisition
filtering, derivation geometry, age, seizure morphology and annotation
differences remain competing hypotheses. The comparison also changes
training population size. Four selected seizures cannot separate these
effects. False alarms occurred in just one recording. Future validation
needs more participants and seizure-free exposure.

## INCART ECG

S groups supraventricular ectopic beats. F denotes fusion of a ventricular
and a normal beat. The fixed, unweighted classifier used 911 S and 410 F
among 50,357 eligible source candidates. All four decisions were available.

| Error accounting | S | F |
|---|---:|---:|
| References / localized / correctly classified | 997 / 990 / 683 | 154 / 146 / 48 |
| Missed by detector / wrong label after matching | 7 / 307 | 8 / 98 |
| Classified as N / S / V / F after matching | 218 / 683 / 87 / 2 | 70 / 6 / 22 / 48 |
| Conditional recall on matches | 68.99% | 32.88% |
| Correct class in two highest scores on matches | 898/990 | 57/146 |
| Median absolute anchor error on matches | 2.58 ms | 14.30 ms |
| Incorrect calls from N / S / V / F / extra detections | 832 / — / 220 / 6 / 182 | 648 / 2 / 336 / — / 34 |
| End-to-end precision | 35.52% | 4.49% |
| Pooled / mean eligible patient recall | 68.51% / 26.79% | 31.17% / 21.56% |
| People without a hit among those with support | 8/18 | 6/10 |
| Pooled recall range after deleting one person at a time | 57.88–72.10% | 14.29–40.57% |

**S is concentrated.** One person contributed 591 references and 448
correct calls. The pooled result understates the frequency of complete
failure in individual people. Most false S calls came from N. In contrast,
F rarely ranked in the first two positions even on true F beats. Median
assigned probability for the true class on matches was .82146 for S and
.000773 for F. One person contributed 56 F references and 34 of the 48
correct F calls. Neither class disappeared in any of 20,000 patient draws.
The deletion ranges measure influence, without confidence guarantees.

**Clock sensitivity.** Comparing native 257 Hz annotation times directly
to 360 Hz anchors within 150 ms changed four assignments relative to
nearest-grid matching. Three N and one V match were lost. The S and F
reference rows were unchanged. One additional extra was called S. This
cannot explain the observed error counts. The primary study retains its
original clock convention.

### Secondary confidence check

The false F calls had median score .9999988 including extras. This
prompted an additional exploratory check outside the review plan. Among
matched N/S/V/F beats only, count incorrect predictions among calls with
winning score at least .99. Exclude extras and unsupported symbols, in
contrast to the end-to-end precision denominator above.

| Wrong / high-score calls | DS1 lower-gate OOF | INCART |
|---|---:|---:|
| S | 5/7 | 52/173 |
| F | 44/70 | 640/680 |

The 640 INCART errors spanned 30 people, with at most 114 from one person.
Severe F overconfidence already appeared during development. A pooled
matched-beat confidence ECE of .0446 on INCART obscures this behavior.
The .99 cutoff is descriptive only. Lead II versus modified II, class
rarity, timing within the beat and annotation conventions warrant controlled
source-side investigation. The evidence does not establish a single cause.
Do not interpret the raw scores as reliable patient-specific probabilities.

## What would distinguish the hypotheses?

On development folds, perturb channel gains and simulate acquisition
filters separately. Measure the effect on the event-to-background
contrast and false alarms per hour. Review discordant events with
independent EEG readers blinded to scores. For ECG, compare predicted
versus reference anchors within the same subjects as a localization
diagnostic. Examine S and F errors by recording and compare paired lead
geometries where available. Check class-specific reliability in held-out
subjects. These are proposals for future checks. The present analysis
did not test any of these interventions.

## Engineering checks and reproduction

An earlier report check could accept swapped subject assignments, an
impossible decision clock or an edited patient-mean recall. New tests
challenge each case. The reporter verifies file membership, subject keys,
clock bounds, reference alignment, event timelines, detector counts,
confusion tables, calibration and resampling results. Local SHA-256 files
detect accidental changes. They cannot authenticate a malicious rewrite.
The original runs predate these files and use pinned hashes. The review
also requires exact scientific agreement with the published aggregate,
including feature shift, and equality of all prediction arrays and patient
histories across runs. Only timings, software versions and Git run metadata
can differ in the aggregate comparison. Numerical differences can fail
this strict check across platforms.

Reuse the local pilot root `$p` from the [pilot commands](EXTERNAL_VALIDATION.md)
and the verified [Part 5 archives](GENERALIZATION_REVIEW.md). Run from the
repository root, keeping both fits separate. Supply the actual paths of
the original local archives if different. Missing or changed source
fingerprints stop the review. Raw inputs and individual predictions stay local.

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$pilot = "outputs/part2/pilot-1797696565477"
$quality = "outputs/part2/qc-1797706515644/result"
$run = "outputs/part5/run-1797714807415"
$dev = "outputs/part5/review-1797717662962/ecg"
$q = "outputs/part7/" + [guid]::NewGuid().ToString()
python scripts/eval_external_pilot.py eeg --root $p --output "$q/eeg" --pilot $pilot --quality $quality --snapshot "$run/part4_grid"
python scripts/eval_external_pilot.py ecg --root $p --output "$q/ecg"
python scripts/report_external_pilot.py --root $q --inputs $p
python scripts/review_external_pilot.py --root $p --repeat $q --development $dev --pilot $pilot --quality $quality --run $run --output "$q/diagnostics"
python -m pytest -q -rs tests/test_external.py tests/test_external_review.py
```

The verified replay took 56.61 s for EEG and 94.00 s for ECG excluding
reporting. All eight EEG and 128 ECG arrays matched exactly. No target
fitting, calibration, cohort substitution, DS2 evaluation or policy
selection took place. Both external cohorts are now exposed. Assess future
changes on a separate, prospectively specified evaluation population.
