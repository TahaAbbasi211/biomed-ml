# Model Card: Bonn EEG Seizure Detection (`eeg_bonn`)

Back to [README](../README.md) · [Detailed EEG Results](EEG.md) · [Limitations](LIMITATIONS.md)

## Intended use

Research and educational benchmarking of seizure vs. non-seizure (binary) and
5-class EEG segment classification in `biomed-ml`, plus interactive signal
inspection in the educational Streamlit demo (`app/streamlit_app.py`).

## NOT intended use

- **Not clinically validated and not a medical device.**
- Do not use for epilepsy diagnosis, seizure monitoring, clinical triage,
  patient management, or treatment decisions.
- The saved demo bundle (`models/eeg_random_forest.joblib`) is trained on all
  500 Bonn recordings solely to power the demo UI and **must not** be used to
  estimate generalization performance.

## Data

- **Source:** University of Bonn, Department of Epileptology EEG time-series
  dataset (sets `Z`, `O`, `N`, `F`, `S`).
- **Size & segmentation:** 500 single-channel recordings (4,097 samples each at
  `173.61 Hz`, ~23.6 s, hardware-bandpassed at roughly `0.53–40 Hz`), cut by
  `BonnEEGDataset` into **11,500** non-overlapping 1-second segments (**178**
  samples each; 23 segments per recording).
- **Classes:** Five classes of **2,300** segments each (100 recordings per set):
  - `S` (label `1`): ictal seizure activity (positive class in binary task, 20% positive)
  - `F` (label `2`): epileptogenic / tumor-zone interictal activity
  - `N` (label `3`): hippocampal formation of opposite hemisphere (interictal)
  - `O` (label `4`): surface EEG, healthy volunteer, eyes closed
  - `Z` (label `5`): surface EEG, healthy volunteer, eyes open
- **Citation:** Andrzejak RG, Lehnertz K, Mormann F, Rieke C, David P, Elger CE
  (2001). Indications of nonlinear deterministic and finite-dimensional
  structures in time series of brain electrical activity: Dependence on
  recording region and brain state. *Physical Review E* 64, 061907.

## Preprocessing & features

- **Classical models (`RandomForestClassifier`, `LogisticRegression`):** 21
  engineered features combining:
  - 10 time-domain statistics (`StatsFeatures`): `mean`, `std`, `min`, `max`,
    `ptp`, `rms`, `skew`, `kurtosis`, `line_length`, `zero_crossings`.
  - 11 Welch PSD spectral features (`BandPowerFeatures`, `fs=173.61`,
    `nperseg=128`): absolute (`*_abs`) and relative (`*_rel`) band power for
    `delta` (0.5–4 Hz), `theta` (4–8 Hz), `alpha` (8–13 Hz), `beta` (13–30 Hz),
    and `gamma` (30–60 Hz), plus `dominant_freq`.
  - `LogisticRegression` wraps `StandardScaler` inside each fold (`MODELS["logreg"]`).
- **1D CNN (`cnn1d`):** `SignalWaveformFeatures(normalize="fold")` fits
  channel-wise mean and standard deviation strictly on the training split of each
  fold (zero leakage) and feeds the standardized 178-sample waveforms directly to
  `TorchCNN1DClassifier`.

## Models

- **1D CNN (`configs/eeg_cnn.yaml`, `configs/eeg_cnn_5class.yaml`):** 3-block
  `Conv1d` + `BatchNorm1d` + `ReLU` + `MaxPool1d` + `AdaptiveAvgPool1d` with
  `class_weight="balanced"` and group-aware internal validation early stopping
  (`epochs=15` binary / `20` 5-class, `batch_size=128`, `lr=0.0015`, `stem_stride=2`).
- **Random Forest (`configs/eeg_rf.yaml`, `configs/eeg_rf_5class.yaml`):**
  `RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)`.
- **Logistic Regression (`configs/eeg_logreg.yaml`):**
  `StandardScaler` + `LogisticRegression(max_iter=1000, class_weight="balanced")`.
- **Saved demo bundle:** `models/eeg_random_forest.joblib` (trained on all
  11,500 segments for `app/streamlit_app.py` inference only).

## Evaluation protocol

- **Binary seizure detection:** 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`,
  grouped by recording ID (`{set}_{file_stem}`) so all 23 segments of a
  recording stay on the same side of every split. Positive class is `1` (`S`).
- **5-class classification:** 80/20 recording-level group holdout (`GroupShuffleSplit`,
  `test_size=0.2`, `seed=42`).

## Results

### Binary seizure vs. non-seizure (5-fold grouped CV, `mean ± std`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| 1D CNN (`configs/eeg_cnn.yaml`) | 0.9794 ± 0.0176 | 0.9289 ± 0.0642 | 0.9752 ± 0.0281 | 0.9507 ± 0.0411 | 0.9951 ± 0.0059 |
| Random forest (`configs/eeg_rf.yaml`) | 0.9748 ± 0.0192 | 0.9312 ± 0.0530 | 0.9443 ± 0.0448 | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Logistic regression (`configs/eeg_logreg.yaml`) | 0.9673 ± 0.0207 | 0.8940 ± 0.0671 | 0.9526 ± 0.0427 | 0.9217 ± 0.0491 | 0.9915 ± 0.0090 |

### 5-class recording holdout (80/20 group split, seed 42)

- Random forest (`configs/eeg_rf_5class.yaml`): `0.7543` accuracy and `0.7345` macro-F1 across all 5 classes.
- 1D CNN (`configs/eeg_cnn_5class.yaml`): `0.7213` accuracy and `0.7202` macro-F1.

### Leakage check (Random forest)

| Random forest | F1 | ROC-AUC |
|---|---|---|
| Group-aware split (used for all results) | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Plain random split (leaky) | 0.9580 | 0.9977 |

## Explainability

![EEG held-out permutation importance](explain_eeg_importance.png)

Permutation importance (`scoring="f1"`, `n_repeats=5`, `seed=42`) was computed
strictly on the held-out validation folds of 5-fold `StratifiedGroupKFold(seed=42)`
using `configs/eeg_rf.yaml` (explicitly excluding `models/eeg_random_forest.joblib`
because it was fit on all Bonn data; see [explain_summary.json](explain_summary.json)).
Time-domain waveform amplitude and complexity dominate seizure detection on unseen
recordings: `line_length` ranks first by a wide margin (`0.2142 ± 0.1165` F1 drop),
followed by `std` (`0.0296 ± 0.0276`) and `rms` (`0.0121 ± 0.0107`), while spectral
features such as `alpha_rel` (`0.0086 ± 0.0032`) and `theta_abs` (`0.0081 ± 0.0083`)
contribute smaller gains. Optional TreeSHAP was skipped cleanly because `shap` is not
installed in the base environment.

## Known limitations

- **Recording-level, not person-level splits:** The Bonn EEG files carry no
  subject identifiers, so splits are grouped by recording, not by person.
  Recordings from the same person may appear on both sides of a split, so the
  numbers may be optimistic for completely new patients.
- **Gamma band cutoff:** Because Bonn recordings were hardware-bandpassed at
  roughly `0.53–40 Hz`, the default `gamma` band (`30–60 Hz`) extends past 40 Hz;
  capping at `30–40 Hz` or dropping gamma changes F1 by at most `0.0010` for
  Random Forest and `0.0028` for Logistic Regression (see [LIMITATIONS.md](LIMITATIONS.md)).
- **Single 5-fold CV run & task difficulty:** Default configs use one 5-fold
  run (`seed=42`). Separating intracranial ictal segments (`S`) from interictal
  and surface recordings is much easier than predicting unseen-patient interictal
  vs. pre-ictal/ictal transitions in continuous clinical EEG (e.g. CHB-MIT).
- **Demo bundle scope:** `models/eeg_random_forest.joblib` is trained on all Bonn
  data, so its score on Bonn samples says nothing about generalization.

## Ethical / safety note

A false negative (missed seizure) or false positive (false alarm) in clinical
EEG monitoring carries direct patient safety and alarm-fatigue risks. Model
outputs in the Streamlit app are uncalibrated Random Forest scores, not
clinical probabilities, and must only be used for educational demonstration.

## Reproduce

```bash
python -m biomed.pipeline configs/eeg_rf.yaml
python -m biomed.pipeline configs/eeg_logreg.yaml
python -m biomed.pipeline configs/eeg_cnn.yaml
python -m biomed.pipeline configs/eeg_rf_5class.yaml
python -m biomed.pipeline configs/eeg_cnn_5class.yaml
python scripts/ablate_eeg_gamma.py
python scripts/make_figures.py
python scripts/explain_models.py --tasks eeg
python -m biomed.train configs/eeg_rf.yaml
```
