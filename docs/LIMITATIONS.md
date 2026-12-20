# Limitations

Back to [README](../README.md) · [EEG Results](EEG.md) · [CHB-MIT Results](CHBMIT.md) · [ECG Results](ECG.md) · Model cards: [EEG](model_card_eeg.md) · [CHB-MIT](model_card_chbmit.md) · [ECG](model_card_ecg.md) · [Heart](model_card_heart.md)

- The [causal pilot](CAUSAL_SIGNALS.md) uses new feature contracts. Its
  signal replay leaves hardware, transport, clinical alarm performance and
  prospective validation open. The older bundles still require offline inputs.
  The [timing and stress review](CAUSAL_REVIEW.md) found missed ventricular
  beats and score changes with flat channels. Finite input alone cannot
  establish electrode quality. The detector has no validated abstention rule.
- The Bonn EEG files carry no subject identifiers, so splits are grouped by
  recording, not by person. Recordings from the same person may appear on both
  sides of a split, so the numbers may be optimistic for completely new
  patients.
- Default EEG and heart configs use a single 5-fold cross-validation run (seed
  42) and report fold-to-fold standard deviation (`<metric>_std`); repeated
  splits can be enabled via `cv.repeats`.
- **EEG gamma band ablation:** The Bonn EEG recordings were hardware-bandpassed
  at roughly 0.53–40 Hz, so the default `gamma` band (30–60 Hz) in
  `BandPowerFeatures` extends above the 40 Hz cutoff. Running
  `scripts/ablate_eeg_gamma.py` (5-fold `StratifiedGroupKFold`, seed 42) shows
  that capping gamma at 30–40 Hz or dropping gamma changes F1 by at most 0.0010
  for Random Forest and 0.0028 for Logistic Regression—well inside the ~±0.048
  fold standard deviation—so the default 21-feature set is left unchanged:

| Model | Band variant | Features | F1 (mean ± std) | ROC-AUC (mean ± std) |
|---|---|---:|---|---|
| Random forest | Default (gamma 30–60 Hz) | 21 | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Random forest | Gamma capped (30–40 Hz) | 21 | 0.9374 ± 0.0455 | 0.9948 ± 0.0061 |
| Random forest | No gamma (0.5–30 Hz) | 19 | 0.9366 ± 0.0456 | 0.9953 ± 0.0056 |
| Logistic regression | Default (gamma 30–60 Hz) | 21 | 0.9217 ± 0.0491 | 0.9915 ± 0.0090 |
| Logistic regression | Gamma capped (30–40 Hz) | 21 | 0.9217 ± 0.0507 | 0.9913 ± 0.0093 |
| Logistic regression | No gamma (0.5–30 Hz) | 19 | 0.9189 ± 0.0526 | 0.9910 ± 0.0096 |

- Class S (supraventricular) remains difficult on conventional DS2.
  The 57-feature RF baseline scores `F1 = 0.1701` on DS2, the 90-feature models
  reach `0.1879–0.1970`, and the Hybrid 1D CNN nearly doubles it to `0.3179`
  (recall `0.4172`, precision `0.2568`), which is still far from clinically
  usable.
- **Offline record-level normalization assumption:** `ECGBeatFeatures`,
  `ECGRhythmFeatures`, `ECGBeatRichFeatures`, and
  `SignalWaveformFeatures(include_group_residual=True)` compute per-record
  median R-R intervals, centered local R-R windows, and/or per-record median
  templates. These require offline recording context. Conventional DS2 shares
  a subject with DS1. [DS2_STRICT](ECG_STRICT.md) excludes record 202.
  Historical class F weight design was informed by DS2 results. The strict
  subset is internal. Historical Stage B DS1 calibration and tuning reused
  dependent global OOF predictions. Historical HistGB stopping split beats,
  and older CNN training could split beats in small cohorts. See the
  [new nested DS1 evaluation](ECG_CALIBRATION.md) for the corrected paths.
  Its 22 subjects support internal comparisons only. Joint fitting of sigmoid
  calibration and decision weights can overfit the inner scores. The outer
  folds evaluate that entire training procedure.
- The final EEG demo model is trained on all Bonn data, so its score on that
  dataset says nothing about performance; use the cross-validation table above.
  The historical ECG demo is associated with a DS1 configuration. Its bundle
  lacks a training manifest. DS2 has 22 subjects, 21 unseen in DS1.
- These benchmark datasets (clean short EEG segments, single-lead MIT-BIH beats,
  303-patient Cleveland cohort) are much simpler than prospective clinical
  deployment; nothing here is clinically validated.

## Uncertainty quantification: nested CV & cluster bootstrap

Because multiple segments come from the same recording (Bonn EEG: 23 segments
per file) and thousands of beats come from the same patient (MIT-BIH DS2:
49,661 beats from 22 patients), **row-level (naive) bootstrap drastically
underestimates uncertainty**. Using `scripts/eval_nested_bootstrap.py`
(`2,000` bootstrap replicates, `seed = 42`), resampling whole recordings or
patients gives much wider — and honest — 95% confidence intervals:

| Cohort & Model | Metric | Naive row/beat 95% CI (width) | Clustered 95% CI (width) | Inflation |
|---|---|---|---:|---:|
| Bonn `S vs {F, N}` · `RF (28)` (`300` recs) | Seizure `F1` | `[0.9502, 0.9625]` (`0.0123`) | `[0.9337, 0.9747]` (`0.0410`) | `3.33×` |
| MIT-BIH `DS2` · `HistGB (90 rich)` (`22` patients) | `Macro-F1 (N, S, V)` | `[0.6967, 0.7096]` (`0.0129`) | `[0.6442, 0.7962]` (`0.1520`) | `11.77×` |
| MIT-BIH `DS2` · `HistGB (90 rich)` (`22` patients) | `Class S F1` | `[0.1701, 0.2061]` (`0.0359`) | `[0.0455, 0.4483]` (`0.4028`) | `11.21×` |

Even though `Hybrid 1D CNN calibrated` reaches higher DS2 point estimates than
`HistGB (90 rich)` (`0.7442` vs. `0.7031` Macro-F1; `0.3280` vs. `0.1879` Class
S F1), the `22`-patient paired cluster bootstrap difference crosses zero (`ΔF1 S
= +0.1401`, `95% CI [-0.1520, +0.2982]`, `p = 0.4438`), confirming that 22 test
patients are insufficient to claim statistical significance for that contrast.
By contrast, `ecg_rf (90 rich)` over `ecg_rf (57 base)` (`ΔMacro-F1 = +0.0201`,
`p = 0.0090`; `ΔF1 S = +0.0268`, `p = 0.0100`) and Bonn `RF (28 +complexity)` over
`RF (21)` (`ΔF1 = +0.0134`, `p = 0.0010`) are statistically significant under
clustered resampling.

Separately, **nested CV (`nested_cross_validate`)** separates hyperparameter
selection (inner folds) from generalization evaluation (untouched outer folds):
on UCI Heart (`303` patients), tuning `LogReg C = 0.05` across all 5 outer folds
raises ROC-AUC (`0.9201 ± 0.0250` vs. `0.9139 ± 0.0240`, paired `p = 0.0370`),
whereas tuning RF tree depth on small data exhibits a positive selection gap
(`0.9126` inner best vs. `0.9071` outer, `gap = +0.0055`), and MIT-BIH DS1
shows `0.7462` inner best vs. `0.7388` outer (`gap = +0.0074`, `std = 0.1993`
across 22 patients). See [nested_bootstrap_ci.png](nested_bootstrap_ci.png) and
[nested_bootstrap_summary.json](nested_bootstrap_summary.json).

## CHB-MIT continuous scalp EEG caveats

- **Subsampled multi-file cohort (`n = 10` subjects):** Evaluated on `10` distinct
  pediatric subjects (`chb01`, `chb02`, `chb03`, `chb05`, `chb08`, `chb11`,
  `chb18`, `chb19`, `chb20`, `chb22`; `chb21` excluded because `SUBJECT-INFO`
  identifies it as a repeat recording of `chb01`), using `2` seizure-bearing
  EDF files per patient (`30` files total, `909.28 MB`) extracted into `4,037`
  4-second windows (`367` ictal positives, `3,670` negatives, `9.09%` positive
  rate after a `±10.0 s` seizure-boundary guard and `10:1` evenly spaced
  negative subsampling). False-alarm rates on 24-hour unsubsampled continuous
  recordings would be much stricter than under a `10:1` subsampled background.
- **Large inter-patient variability & CNN calibration gap:** On `n = 10`
  unseen patients under 5-fold patient-wise `StratifiedGroupKFold`, Random
  Forest achieves `0.5324 ± 0.1608` F1 (pooled OOF F1 `0.4994 [0.3809, 0.6783]`,
  OOF ROC-AUC `0.8565 [0.7970, 0.9322]`, OOF PR-AUC `0.5545`). Under
  Leave-One-Patient-Out (`LeaveOneGroupOut`), RF F1 spans from `0.9254` on
  `chb22` (`0.9231` on `chb11`) down to `0.0909` on `chb18` (`Recall = 0.0476`)
  and `0.3578` on `chb02` (`FPR = 33.66%`). Meanwhile, the uncalibrated 1D CNN
  reaches `0.8833 ± 0.0837` fold-mean ROC-AUC but drops to `0.8037 [0.7453, 0.8870]`
  when pooling OOF predictions across folds (`0.2916` OOF F1), showing
  substantial probability-scale shift across unseen patients.
- **Patient leakage hazard:** Ignoring patient boundaries with a naive random
  5-fold split inflates F1 by `+0.3163` for Random Forest (`0.5324 -> 0.8487`)
  and `+0.3426` for HistGB (`0.5147 -> 0.8573`). See [CHBMIT.md](CHBMIT.md),
  [model_card_chbmit.md](model_card_chbmit.md),
  [chbmit_analysis.png](chbmit_analysis.png), and
  [chbmit_summary.json](chbmit_summary.json).
