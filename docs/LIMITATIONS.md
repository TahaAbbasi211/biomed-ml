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
  42) and report fold-to-fold standard deviation (`<metric>_std`). Repeated
  splits can be enabled via `cv.repeats`.
- **Historical EEG gamma ablation** · The original run has no verified manifest. The Bonn EEG recordings were hardware-bandpassed
  at roughly 0.53–40 Hz, so the default `gamma` band (30–60 Hz) in
  `BandPowerFeatures` extends above the 40 Hz cutoff. Running
  `scripts/ablate_eeg_gamma.py` (5-fold `StratifiedGroupKFold`, seed 42) shows
  that capping gamma at 30–40 Hz or dropping gamma changes F1 by at most 0.0010
  for Random Forest and 0.0028 for Logistic Regression in this comparison.
  Fold variability alone cannot establish equivalence. The default retains 21 features.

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
- The [Streamlit bundles](STREAMLIT.md) lack verified training manifests.
  Hash checks establish byte identity only. Displayed score dispersion
  cannot establish individual risk, validated uncertainty or input quality.
- The [Cleveland study](model_card_heart.md) treats 303 rows as independent.
  Patient identity and upstream target conversion cannot be verified from
  this CSV alone. No benchmark here has prospective clinical validation.

## Resampling and model comparisons

The [historical study](nested_bootstrap_summary.json) used 2,000 draws,
seed 42, on fixed predictions. In these examples resampling rows produced
narrower nominal intervals than resampling whole recordings or people.
Bonn lacks person IDs. The conventional DS2 results include the subject
shared with DS1. Each clustered estimate still pools the sampled rows.

| Cohort & Model | Metric | Naive row/beat 95% CI (width) | Clustered 95% CI (width) | Inflation |
|---|---|---|---:|---:|
| Bonn `S vs {F, N}` · `RF (28)` (`300` recs) | Seizure `F1` | `[0.9502, 0.9625]` (`0.0123`) | `[0.9337, 0.9747]` (`0.0410`) | `3.33×` |
| MIT-BIH `DS2` · `HistGB (90 rich)` (`22` patients) | `Macro-F1 (N, S, V)` | `[0.6967, 0.7096]` (`0.0129`) | `[0.6442, 0.7962]` (`0.1520`) | `11.77×` |
| MIT-BIH `DS2` · `HistGB (90 rich)` (`22` patients) | `Class S F1` | `[0.1701, 0.2061]` (`0.0359`) | `[0.0455, 0.4483]` (`0.4028`) | `11.21×` |

The historical calibrated CNN minus HistGB difference in conventional
DS2 class S F1 was +0.1401 [−0.1520, +0.2982]. The interval is compatible
with effects in both directions. The original paired bootstrap reported
twice the smaller sign tail with a plus-one correction. These uncentered
fractions lack a calibrated null test and adjustment for multiple searches.
The same caveat applies to the reported forest and Cleveland comparisons.
See the [archive figure](nested_bootstrap_ci.png) for historical values.

Intervals omit model-selection and training variability. Unsupported
class F1 can contribute zero while undefined AUC draws are omitted.
The [strict ECG report](ECG_HOLDOUT.md) gives class support and paired
adjusted intervals. The [patient analysis](PATIENT_STATISTICS.md)
separates equal-patient and pooled estimates. The [statistical review](STATISTICAL_REVIEW.md)
documents small-cohort undercoverage and refitting sensitivity.

## Scalp EEG sampling and transport

The [historical benchmark](CHBMIT.md) used 20 seizure-bearing EDFs and
ten summaries. It retained 367 positive and 3,670 negative windows after
labeling positives first, applying guards to the remainder and sampling
background. Random splitting raised forest fold F1 from 0.5324 to 0.8487
by allowing the same patients on both sides. A window false-positive
fraction cannot supply a false alarm rate per hour.

The [event pilot](CHBMIT_EVENTS.md) added ten declared-zero EDFs.
The 30 recordings still cover selected intervals with gaps. Warnings can
span multiple windows and detection delay is conditional on a hit.
The [Siena pilot](EXTERNAL_VALIDATION.md) included only four seizure-bearing
files and missed every event. The separate INCART study exposed weak
fusion precision and marked variation in supraventricular recall.
Cross-site differences do not isolate a cause. Both target cohorts are
now exposed for future model design. See [endpoint definitions and
conditional intervals](RESULTS.md).
