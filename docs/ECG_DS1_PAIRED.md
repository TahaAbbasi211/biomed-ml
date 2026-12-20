# Part 1C opening analysis · paired uncertainty on DS1

## Analysis plan recorded 2026-12-19

This is a retrospective analysis of the local predictions underlying the
[published Part 1B results](ECG_CALIBRATION.md) at
`028d81811418a71992c705760a422c4b5df3e45d`. Aggregate results were
already known when the contrasts were specified. This plan precedes the
new resampling calculation only. It cannot confer prospective validation.

- Use the archived five outer folds and three inner folds, seed 42. Require
  the same beat IDs, record and subject identities, targets and outer folds
  across HistGB (fixed 25 iterations), logistic regression and random forest.
  Keep the separate 75-iteration development selection out of this analysis.
- Include all five archived rules for each model. Compare the joint sigmoid
  plus tuned decision rule with F weight 1 against raw argmax within each
  model, in that direction. This measures the combined procedure. Keep
  historical F suppression descriptive because DS2 informed its design.
- Primary endpoint for these three contrasts is pooled N/S/V/F macro-F1.
  Report the three paired percentile intervals with Bonferroni tail allocation
  (0.05 / 6 per tail). This is an approximate family-level summary. Make no
  significance, superiority or model-selection claims. All other intervals
  are marginal 95% descriptive intervals.
- Show historical pooled N/S/V macro-F1, F1 by class and pooled accuracy.
  Also average each patient's accuracy with equal weight. This describes
  performance for a uniformly sampled patient followed by a uniformly sampled
  beat within that patient. It differs from accuracy for a uniformly sampled beat.
- Draw 22 subjects with replacement 10,000 times using NumPy PCG64 seed 42.
  Each draw uses the same subject multiplicities for all rules and retains
  all beats from each sampled subject. Never resample individual beats.
  Keep the four class positions fixed. Use the Part 1B zero-division rule
  for F1, report draws lacking true support and count contributing subjects.
  A missing true class provides no evidence about sensitivity.
- Condition on saved outer predictions. Training populations overlap across
  folds. These intervals omit refitting, split selection and tuning variability.
  No new DS2 or DS2_STRICT results, CNN fits or external validation enter this step.
  Subject tables and per-beat evidence stay local under ignored outputs.

## Results on 50,969 beats from 22 subjects

The [aggregate report](ecg_ds1_paired_summary.json) includes all 15 rules
and their bootstrap summaries. The table shows the planned differences in
pooled four-class macro-F1. Each difference uses unrounded values, computed
as sigmoid with tuned S/V weights and F weight 1 minus raw argmax.

| Model | Raw | Sigmoid with weights | Difference | Paired 98.33% interval |
|---|---:|---:|---:|---:|
| HistGB | 0.5938 | 0.5384 | −0.05534 | [−0.08801, −0.00443] |
| Logistic regression | 0.4801 | 0.4380 | −0.04214 | [−0.11063, 0.02037] |
| Random forest | 0.5649 | 0.5607 | −0.00418 | [−0.08380, 0.05306] |

Only the HistGB interval stayed below zero in these resamples. Intervals for
logistic regression and random forest span both signs. The analysis uses the
archived Windows logistic predictions and inherits the documented solver sensitivity.

| Model | Rule | N/S/V macro-F1 | S F1 | F F1 | Beat accuracy | Mean patient accuracy |
|---|---|---:|---:|---:|---:|---:|
| HistGB | Raw | 0.7443 | 0.3824 | 0.1421 | 0.9430 | 0.9455 |
| HistGB | Sigmoid with weights | 0.7179 | 0.3238 | 0.0000 | 0.9380 | 0.9400 |
| Logistic regression | Raw | 0.5820 | 0.1256 | 0.1747 | 0.8552 | 0.8628 |
| Logistic regression | Sigmoid with weights | 0.5840 | 0.0454 | 0.0000 | 0.8913 | 0.9052 |
| Random forest | Raw | 0.7253 | 0.3721 | 0.0838 | 0.9367 | 0.9370 |
| Random forest | Sigmoid with weights | 0.7477 | 0.3563 | 0.0000 | 0.9515 | 0.9536 |

The historical three-class average improved for the forest even as S F1
fell and F F1 dropped to zero. A positive F weight allowed F decisions,
but none of the three joint rules correctly identified a fusion beat.
The numbers of subjects contributing N, S, V and F were 22, 16, 17 and
10 respectively. Every draw contained all four true classes. These counts
do not establish adequate coverage of the range of patient presentations.

## Local reproduction

Run from the repository root with the archived local Part 1B directory
containing `summary.json` and the three model NPZ files. The public JSON
alone cannot reproduce patient-level intervals. The command checks the
protocol, model parameters, fold weights, confusion matrices and pooled
metrics against Part 1B, then audits identities and decisions before sampling.
It rejects a different benchmark run whose checked results differ.

```powershell
python scripts/eval_ecg_ds1_paired.py --run outputs/part1b/20261218T191415114982Z
python -m pytest -q -rs tests/test_ecg_paired.py
```

Each invocation creates a new UTC directory under `outputs/part1c/`.
Only `summary.json` is suitable for aggregate reporting. Keep
`subjects.json` local. It contains subject-specific confusion matrices,
class support and source file checksums. Two local runs reproduced both
files byte for byte. The program performs no model fitting or holdout scoring.
