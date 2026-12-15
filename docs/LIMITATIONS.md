# Limitations

Back to [README](../README.md) · [EEG Results](EEG.md) · [ECG Results](ECG.md) · Model cards: [EEG](model_card_eeg.md) · [ECG](model_card_ecg.md) · [Heart](model_card_heart.md)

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

- Class S (supraventricular) remains the hardest class across unseen patients:
  the 57-feature RF baseline scores `F1 = 0.1701` on DS2, the 90-feature models
  reach `0.1879–0.1970`, and the Hybrid 1D CNN nearly doubles it to `0.3179`
  (recall `0.4172`, precision `0.2568`), which is still far from clinically
  usable.
- **Offline record-level normalization assumption:** `ECGBeatFeatures`,
  `ECGRhythmFeatures`, `ECGBeatRichFeatures`, and
  `SignalWaveformFeatures(include_group_residual=True)` compute per-record
  median R-R intervals, centered local R-R windows, and/or per-patient median
  beat templates across all beats of each recording. Because DS1 and DS2 are
  patient-disjoint there is zero inter-patient leakage, but the features assume
  offline access to a patient's full recording rather than causal streaming.
- The final EEG demo model is trained on all Bonn data, so its score on that
  dataset says nothing about performance; use the cross-validation table above.
  (By contrast, `models/ecg_hist_gb_rich_ds1_cv.joblib` is trained strictly on
  DS1 so DS2 beats in the app remain unseen.)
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
