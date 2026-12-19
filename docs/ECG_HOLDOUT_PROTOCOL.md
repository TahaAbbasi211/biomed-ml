# Part 1C · locked MIT-BIH holdout protocol v1

Recorded locally on 2026-12-19 before computing new holdout scores.
The [development analysis](ECG_DS1_PAIRED.md), historical holdout scores
and prior DS2 influence on F suppression are known. This is an internal,
retrospective comparison. It has no prospective registration or external cohort.

## Population and training

Use the reviewed Part 1B estimators, seed 42, one CPU thread, record-local
90-feature single-lead representation. Use DS1 only for training (22 subjects,
50,969 beats). Preserve recording boundaries for filtering, RR and morphology.
The final estimator fits once per configuration on all DS1 beats. Both
HistGB fits disable automatic stopping. Logistic regression uses the original
balanced, scaled L-BFGS configuration and tolerance. Fit the scaler on DS1.

| Candidate | Decision rules |
|---|---|
| HistGB, fixed 25 iterations | All five below |
| Logistic regression | All five below |
| ECG random forest, 50 trees | All five below |
| HistGB, 75 iterations selected previously on DS1 | Raw only |

Use raw argmax, temperature argmax, sigmoid argmax, sigmoid with tuned
weights and F weight 1, and sigmoid with tuned weights and F weight 0.
F suppression is a historical sensitivity analysis. No CNN fit is budgeted.
The selected 75-iteration model has no matching archived calibration inputs.

Fit the final temperature and sigmoid maps separately for each eligible
model on its audited **raw** DS1 outer out-of-fold predictions. These
are training inputs for a new DS2 prediction task. Never re-split these
predictions to estimate performance within DS1. Use the same mapped DS1
rows for joint sigmoid weight training with the published S/V grids, N=1,
maximizing N/S/V macro-F1, then S F1, then grid order. The base fits behind
the maps used fewer patients than the final refit, which can shift calibration.
Save the choices and parameters before loading DS2. No changes after scoring.

## Evaluation and uncertainty

Predict the complete conventional DS2 once per estimator. Use the same
sample-aligned probabilities and decisions for the strict subset, excluding
only record 202. The primary cohort is DS2_STRICT (21 unseen subjects,
47,527 beats). Conventional DS2 (22 subjects, 49,661 beats) shares one
patient through records 201 and 202. Its results are descriptive. Neither
the difference in population nor the two overlapping cohorts constitute
independent replications or quantify causal leakage bias.

The primary endpoint is pooled N/S/V/F macro-F1. Compare candidate minus
reference on the strict cohort in one family of six paired contrasts:

1. Sigmoid with tuned weights and F=1 versus raw within each of the first
   three models (three differences).
2. Raw logistic regression, raw forest and raw HistGB 75 versus raw
   HistGB 25 (three differences).

Use 10,000 paired subject bootstrap draws per cohort (PCG64 seed 42).
Preserve all beats and subject multiplicities. Use percentile intervals
with Bonferroni tail probability 0.05/12 for the primary family (99.1667%
per contrast). Show the same contrasts on conventional DS2 for context.
Other intervals are marginal 95% descriptions. Use fixed N/S/V/F order
and zero for undefined F1, with subject support and absent-draw counts.
Report pooled and equal-patient accuracy, historical N/S/V macro-F1, all
classes, confusion counts, log loss, Brier, top-label and S calibration
error and S average precision. Only probabilities enter calibration metrics.
Intervals condition on the fitted predictions and omit refitting variability.
Do not select a winning policy from these scores or claim clinical readiness.
Keep individual predictions and subject tables local.
