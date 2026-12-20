# Part 1C · classical ECG models on held-out MIT-BIH recordings

[Protocol fixed before scoring](ECG_HOLDOUT_PROTOCOL.md) · [Aggregate results](ecg_holdout_summary.json) · [DS1 analysis](ECG_DS1_PAIRED.md) · [Identity definitions](ECG_STRICT.md)

**All six adjusted intervals include zero.** These comparisons leave
substantial uncertainty about relative performance on other patients.
They do not establish equivalence. There was no selection on the new scores.

## What was measured

On 2026-12-19, the three Part 1B estimators and the DS1-selected 75-iteration
HistGB were each fitted once on all 50,969 DS1 beats from 22 subjects. The
final calibration maps used the archived five-fold raw DS1 OOF predictions.
The sigmoid maps and decision weights were jointly trained. No held-out
labels entered either fit. DS1 validation subjects did not contribute to
the base fits behind their own OOF probabilities. Each final refit used more
subjects than those base fits.

The script wrote the training manifest before opening DS2. Each estimator
produced a single aligned DS2 probability table. A common mask retained
47,527 of 49,661 beats for the primary cohort. Only the 2,134 beats of
record 202 were excluded. The 21 strict subjects are absent from DS1. The
conventional population has one additional subject already seen via record
201. Both populations have historical design exposure.

## Raw decisions

The first table uses DS2_STRICT only. Patient accuracy averages the accuracy
within each subject with equal weights. Other scores pool beats.

| Model | Beat accuracy | Patient accuracy | N/S/V macro-F1 | N/S/V/F macro-F1 | S F1 | F F1 |
|---|---:|---:|---:|---:|---:|---:|
| HistGB 25 | 0.9322 | 0.9274 | 0.6989 | 0.6769 | 0.1828 | 0.6109 |
| Logistic regression | 0.8634 | 0.8589 | 0.6581 | 0.5251 | 0.1219 | 0.1263 |
| Random forest | 0.9366 | 0.9317 | 0.6983 | 0.6442 | 0.1846 | 0.4820 |
| HistGB 75 | 0.9424 | 0.9372 | 0.7069 | 0.6572 | 0.1809 | 0.5084 |

The earlier DS1 search optimized mean fold N/S/V macro-F1. In this strict
cohort the 75-iteration fit increased the three-class point estimate and
decreased the four-class estimate relative to 25 iterations. Both used
explicitly disabled early stopping. The historical automatic-stopping
model remains a separate [Part 1A result](ecg_strict_summary.json).

| Raw model | Conventional DS2 N/S/V/F macro-F1 | DS2_STRICT N/S/V/F macro-F1 |
|---|---:|---:|
| HistGB 25 | 0.6748 | 0.6769 |
| Logistic regression | 0.5242 | 0.5251 |
| Random forest | 0.6463 | 0.6442 |
| HistGB 75 | 0.6613 | 0.6572 |

These are overlapping populations with different class mixtures. The
change in score cannot identify a causal effect of patient overlap.

## Calibration and decision rules

The table uses DS2_STRICT. Joint decisions multiply sigmoid probabilities
by the DS1 weights below in N/S/V/F order. Brier is the mean per-beat sum
of squared class-probability errors. It uses unweighted probabilities.
The aggregate JSON includes the five rules per base and the raw 75-iteration
comparison, including the historical F=0 rule for the three eligible bases.

| Model | Joint weights | Raw Brier | Sigmoid Brier | Joint N/S/V/F macro-F1 | Joint S F1 | Joint F F1 |
|---|---|---:|---:|---:|---:|---:|
| HistGB 25 | 1, 6, 1.5, 1 | 0.1181 | 0.0938 | 0.5433 | 0.1818 | 0.0788 |
| Logistic regression | 1, 12, 2, 1 | 0.2403 | 0.0992 | 0.5035 | 0.1306 | 0.0000 |
| Random forest | 1, 8, 1.5, 1 | 0.1164 | 0.0951 | 0.5179 | 0.1667 | 0.0000 |

Sigmoid calibration reduced the pooled Brier score in all three models.
The corresponding joint decisions had lower four-class macro-F1 point
estimates. HistGB 25 correctly detected 208 of 387 F beats under raw
argmax and 16 under the joint rule. The other two joint rules made no
F predictions despite positive F weights. Temperature scaling preserved
the raw decisions. Weighting changes decisions without changing Brier,
log loss or the calibration errors for a given probability source.

## Paired uncertainty

![Six strict four-class differences and adjusted subject bootstrap intervals](ecg_holdout_intervals.png)

Each contrast reuses the same 10,000 subject multiplicity vectors. Values
in the figure are percentage points. The intervals condition on the trained
models, calibration and weights. Refitting and candidate selection can
introduce further variation. The limited number of subjects makes tail
estimates particularly sensitive to the observed case mix.

Only 6 of 21 subjects contributed F beats. A descriptive check after scoring
found that one contributed 362 of 387 F beats (93.5%). The largest individual
share for S was 1,381 of 1,781 (77.5%). Fourteen strict draws and four
conventional draws had zero true F support. These draws retain the fixed
four-class denominator with F F1 set to zero. This convention does not
provide evidence about sensitivity in those draws.

The study uses annotated peaks, future intervals and full-record context.
There is no independent external validation, streaming evaluation or CNN
comparison here. Logistic regression retains the documented [numerical
sensitivity](ECG_CALIBRATION.md#logistic-regression-reproducibility).

## Reproduction and verification

The original run used the local Part 1B archive, the original WFDB triples
and one CPU thread. The Python and package versions, settings, map parameters,
weights and timing are in the summary. The recorded Git SHA is the parent
checkout with uncommitted changes. The script checks the reference summary
and requires matching DS1 inputs. A regenerated run with different solver
results may fail the archive check. Keep such a run separate.

```powershell
python scripts/eval_ecg_locked.py --run outputs/part1b/20261218T191415114982Z
python scripts/plot_ecg_locked.py --summary docs/ecg_holdout_summary.json --out outputs/part1c/intervals.png
python -m pytest -q -rs tests/test_ecg_locked.py tests/test_ecg_paired.py tests/test_mitbih_protocols.py
```

Each benchmark run uses a new directory under `outputs/part1c/`. The plot
command requires an unused destination. The published-style summary is
the aggregate-only copy of `summary.json`. Keep `predictions.npz`,
`splits.json` and both subject tables local. The manifest digest covers the
LF-normalized lock file. The protocol digest covers the LF-normalized plan.

An independent local calculation from saved rows reproduced all 32 confusion
matrices, subject tables, class metrics, probability metrics and all 12
paired four-class intervals across the two populations. All 16 rules in
each population used the same target vector and membership. No second
holdout fit was needed for these checks.
