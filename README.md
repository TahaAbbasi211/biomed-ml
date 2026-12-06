# biomed-ml

An extensible machine learning framework for biomedical data. Datasets,
feature extractors, models and experiments are separate modules, and an
experiment is just a small YAML file. Includes modules for Bonn EEG seizure
detection, MIT-BIH ECG heartbeat arrhythmia classification, and UCI Cleveland
heart disease prediction.

![Streamlit demo](docs/app.png)

## Results: seizure vs. non-seizure EEG

The Bonn dataset has 11,500 one-second EEG segments (178 samples each) cut
from 500 recordings, in five classes with 2,300 segments each. Class 1 is
seizure activity and classes 2-5 are non-seizure, so the binary task is 20%
positive.

Evaluation: 5-fold `StratifiedGroupKFold` (seed 42), where all segments of
one recording stay on the same side of the split. Precision, recall and F1
are for the seizure class. Values are `mean ± std` over the 5 folds.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| 1D CNN (`configs/eeg_cnn.yaml`) | 0.9794 ± 0.0176 | 0.9289 ± 0.0642 | 0.9752 ± 0.0281 | 0.9507 ± 0.0411 | 0.9951 ± 0.0059 |
| Random forest (`configs/eeg_rf.yaml`) | 0.9748 ± 0.0192 | 0.9312 ± 0.0530 | 0.9443 ± 0.0448 | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Logistic regression (`configs/eeg_logreg.yaml`) | 0.9673 ± 0.0207 | 0.8940 ± 0.0671 | 0.9526 ± 0.0427 | 0.9217 ± 0.0491 | 0.9915 ± 0.0090 |

The 1D CNN operates directly on fold-standardized 178-sample waveforms with
group-aware internal early stopping, achieving the highest mean F1
(`0.9507 ± 0.0411` vs. `0.9376 ± 0.0475` for Random forest), though the gain
remains within one fold standard deviation.

Accuracy alone is misleading here: a model that always answers "no seizure"
already gets 0.80 accuracy with zero recall. On the 5-class group holdout split
(80/20 recording split, seed 42), Random forest (`configs/eeg_rf_5class.yaml`)
reaches `0.7543` accuracy and `0.7345` macro-F1 across all 5 classes, while the
1D CNN (`configs/eeg_cnn_5class.yaml`) scores `0.7213` accuracy and `0.7202`
macro-F1 (stronger on seizure/eyes-closed/eyes-open, weaker separating tumor vs.
healthy non-seizure areas from raw segments alone).

![Confusion matrix](docs/confusion_matrix.png)
![ROC and precision-recall](docs/roc_pr.png)

### Why the split matters

Every recording is cut into 23 segments. A plain random split puts segments
of the same recording in both train and test, which inflates the score:

| Random forest | F1 | ROC-AUC |
|---|---|---|
| Group-aware split (used for all results) | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Plain random split (leaky) | 0.9580 | 0.9977 |

![Example signals](docs/signals.png)

## Results: ECG arrhythmia classification (MIT-BIH)

Single-lead ECG beats from the MIT-BIH Arrhythmia Database (360 Hz, 44
non-paced records; paced records 102, 104, 107, 217 excluded per AAMI) are
bandpass filtered (0.5–40 Hz, 3rd-order Butterworth), segmented around annotated
R peaks (90 samples before, 110 after, plus pre/post R-R intervals), assigned
AAMI labels N, S, V, F (Q/unclassifiable dropped), and evaluated with either:
- 57 baseline features (`ECGBeatFeatures`),
- 90 extended physiological features (`ECGBeatRichFeatures`: 57 base + 10 local
  rhythm/prematurity features + 23 patient-median template & P/QRS/ST-T regional
  morphology features), or
- a 2-channel Hybrid 1D CNN + 15 rhythm-context features (`SignalWaveformFeatures`
  with beat waveform and per-patient median residual channel + `ECGRhythmFeatures`,
  `configs/ecg_cnn.yaml`).

Evaluation follows the inter-patient split of de Chazal et al. (2004): train on
DS1 (22 patients, 50,969 beats) and evaluate once on unseen DS2 patients (22
patients, 49,661 beats).

![Example ECG beats](docs/ecg_beats.png)

| Split | Patients | Total beats | N (0) | S (1) | V (2) | F (3) |
|---|---:|---:|---:|---:|---:|---:|
| DS1 (train / CV) | 22 | 50,969 | 45,824 | 943 | 3,788 | 414 |
| DS2 (test holdout) | 22 | 49,661 | 44,218 | 1,836 | 3,219 | 388 |

**Why class F is excluded from `macro_labels`:** Fusion beats (F) make up under
1% of DS1 (`414 / 50,969`, 0.81%), and ~90% of DS1 F beats (`372 / 414`) come
from a single patient (record 208). Because patient-generalizable F prediction
is not feasible from these counts, `macro_labels` is set to `[0, 1, 2]` (N, S, V)
across all MIT-BIH configs.

### DS1 patient-grouped cross-validation

On DS1 5-fold patient-grouped CV (`StratifiedGroupKFold`, seed 42, values
`mean ± std` over the 5 folds), replacing the 57 base features with the 90
extended physiological features raises `[N, S, V]` macro-F1 across tree models
from `0.6510 ± 0.1585` to `0.7562 ± 0.1237`:

| Model & Features | Config | Accuracy | Macro-F1 (N, S, V) | F1 N | F1 S | F1 V |
|---|---|---:|---:|---:|---:|---:|
| `ecg_rf` (57 base) | `configs/ecg_rf_ds1_cv.yaml` | 0.8990 ± 0.0656 | 0.6510 ± 0.1585 | 0.9446 ± 0.0381 | 0.3146 ± 0.3533 | 0.6939 ± 0.1776 |
| `logreg` (90 rich) | `configs/ecg_logreg_rich_ds1_cv.yaml` | 0.8574 ± 0.0821 | 0.6319 ± 0.1735 | 0.9305 ± 0.0438 | 0.2572 ± 0.3716 | 0.7082 ± 0.1620 |
| `ecg_rf` (90 rich) | `configs/ecg_rf_rich_ds1_cv.yaml` | 0.9339 ± 0.0437 | 0.7335 ± 0.1339 | 0.9648 ± 0.0265 | 0.4170 ± 0.3449 | 0.8186 ± 0.1432 |
| `hist_gb` balanced (90 rich) | `configs/ecg_hist_gb_rich_ds1_cv.yaml` | 0.9466 ± 0.0293 | 0.7562 ± 0.1237 | 0.9734 ± 0.0176 | 0.4294 ± 0.3410 | 0.8658 ± 0.0777 |

### How the decision weights were chosen

The per-class decision weights `[1.0, 1.0, 0.75, 0.0]` (for N, S, V, F) in
`configs/ecg_rf.yaml` were selected on DS1 using patient-grouped 5-fold CV
(`StratifiedGroupKFold`, seed 42) via `scripts/select_ecg_weights.py`
(`docs/ecg_weights_ds1.json`). The script writes to
`outputs/ecg_weights_ds1.json`, and the generated file was copied to
`docs/ecg_weights_ds1.json`. While the weight-selection script uses DS1 only,
the decision to fix `F = 0` was originally made earlier after seeing DS2
behaviour in a previous project, and the current justification
(`414 / 50,969` F beats in DS1, `372 / 414` from record 208) is based on DS1
statistics and was written afterwards. Out-of-fold probabilities from `ecg_rf`
were evaluated over an explicit grid (`N = 1.0`,
`S in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]`, `V in [0.5, 0.75, 1.0, 1.5, 2.0]`,
with `F = 0.0`). The selected weights `[1.0, 1.0, 0.75, 0.0]` maximized DS1
out-of-fold `[N, S, V]` macro-F1 at `0.6487`. The five best weight vectors in
`docs/ecg_weights_ds1.json` differ by only 0.0056 (~0.006) macro-F1 (`0.6487`,
`0.6455`, `0.6446`, `0.6442`, `0.6431`). Given that the DS1 fold standard
deviation of macro-F1 is `0.1585`, the choice among neighbouring weights is
not statistically meaningful.

### Final DS2 evaluation (DS1 -> DS2 unseen-patient holdout)

| Model & Features | Config | Accuracy | Macro-F1 (N, S, V) | F1 N (44,218) | F1 S (1,836) | F1 V (3,219) |
|---|---|---:|---:|---:|---:|---:|
| `ecg_rf` plain (57 base) | `configs/ecg_rf_plain.yaml` | 0.8816 | 0.6702 | 0.9341 | 0.1701 | 0.9065 |
| `ecg_rf` weighted (57 base) | `configs/ecg_rf.yaml` | 0.9275 | 0.6818 | 0.9622 | 0.1701 | 0.9130 |
| `logreg` (90 rich) | `configs/ecg_logreg_rich.yaml` | 0.8553 | 0.6570 | 0.9186 | 0.1238 | 0.9286 |
| `ecg_rf` (90 rich) | `configs/ecg_rf_rich.yaml` | 0.9372 | 0.7019 | 0.9665 | 0.1970 | 0.9423 |
| `hist_gb` balanced (90 rich) | `configs/ecg_hist_gb_rich.yaml` | 0.9370 | 0.7031 | 0.9666 | 0.1879 | 0.9549 |
| Hybrid 1D CNN (2ch + 15 RR) | `configs/ecg_cnn.yaml` | 0.9105 | 0.7306 | 0.9514 | 0.3179 | 0.9225 |

![ECG model comparison](docs/ecg_model_comparison.png)
![ECG confusion matrices](docs/ecg_confusion_matrix.png)

On the 57-feature baseline, the weighted rule improves `[N, S, V]` macro-F1 by
only `0.0116` (`0.6818` vs. `0.6702`), mostly because `F = 0` moves false F
predictions back to N (`2,487` of `2,623` beats predicted as F move to N,
including `2,356` true N beats). Adding the 90 physiological features lifts `ecg_rf`
and `hist_gb` above `0.70` macro-F1 and `0.94+` V-class F1, while the Hybrid
1D CNN (`2ch + 15 RR`) reaches the highest DS2 `[N, S, V]` macro-F1 (`0.7306`)
and nearly doubles DS2 Class S F1 (`0.3179`, recall `0.4172`, precision `0.2568`).

> [!NOTE]
> The ECG benchmarks in this repository (57-feature RF, 90-feature RF/LogReg/HistGB,
> and 2-channel Hybrid 1D CNN) are standalone benchmark implementations and are
> separate from the BioVanta website model (**HistGradientBoosting**, 84 features,
> v3.1.0), which lives in the [BioVanta website](https://biovanta.ir/en/).

## Results: heart disease (UCI Cleveland)

The UCI Cleveland heart disease dataset (`data/heart/heart.csv`, 303 patients,
13 clinical features) uses `heart_tabular` preprocessing (median/most-frequent
imputation, standard scaling, and one-hot encoding fitted inside each fold).

Evaluation: 5-fold `StratifiedKFold` (seed 42). Values are `mean ± std` over the
5 folds:

| Model | Config | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic regression | `configs/heart_logreg.yaml` | 0.8415 ± 0.0451 | 0.8498 ± 0.0645 | 0.7979 ± 0.0851 | 0.8206 ± 0.0554 | 0.9139 ± 0.0240 |
| Random forest | `configs/heart_rf.yaml` | 0.8449 ± 0.0246 | 0.8421 ± 0.0529 | 0.8201 ± 0.0438 | 0.8292 ± 0.0239 | 0.9134 ± 0.0249 |

With only 303 samples (~60 patients per validation fold), a single test-split
ROC-AUC has high variance, as shown by the fold-to-fold standard deviations
above.

## How it works

1. `BonnEEGDataset` reads the raw `.mat` files and cuts each signal into
   178-sample segments (about 1 second at 173.61 Hz); `MITBIHDataset` extracts
   beat windows and R-R intervals from WFDB records; `HeartDiseaseDataset` reads
   tabular clinical features.
2. Feature extractors turn each segment or beat into a feature matrix or a
   multi-channel/multi-modal `SignalBatch` (`src/biomed/data.py`):
   - EEG: 10 time-domain statistics (`StatsFeatures`) + 11 Welch spectral
     features (`BandPowerFeatures`) = 21 features, or fold-standardized raw
     waveforms (`SignalWaveformFeatures`)
   - ECG: 57 base features (`ECGBeatFeatures`), 90 physiological features
     (`ECGBeatRichFeatures`), or a 2-channel `SignalBatch` (beat + patient
     median residual) paired with 15 rhythm features (`ECGRhythmFeatures`)
3. A scikit-learn or optional PyTorch 1D CNN model (with optional preprocessing
   pipeline, fold-safe stateful feature fitting, and per-class decision weights)
   is trained and evaluated with group-aware cross validation or a group holdout
   split.
4. A multi-tab Streamlit app (`app/streamlit_app.py`) loads the trained EEG
   model (`models/eeg_random_forest.joblib`) and DS1-trained ECG model
   (`models/ecg_hist_gb_rich_ds1_cv.joblib`) for interactive upload or local
   Bonn / unseen DS2 beat inspection.

## Project structure

```
.github/workflows/
    tests.yml                CI workflow running pytest on push and pull_request
src/biomed/
    data.py                  SignalBatch multi-channel/aux container
    datasets/                one class per dataset (BaseDataset contract)
    features/                stateless & stateful feature extractors (EEG, ECG, SignalWaveform)
    models/                  sklearn registry, TorchCNN1DClassifier, WeightedDecisionClassifier
    evaluation/              group-aware CV, holdout, metrics, binary & multiclass OOF
    preprocessing.py         fold-safe preprocessors (heart_tabular, standard_scaler)
    pipeline.py              runs an experiment described by a YAML config
    compare.py               compares saved experiment summaries in outputs/
    train.py                 trains a final model bundle on configured data
    inference.py             parsing, segmentation, and model-agnostic prediction helpers
configs/
    eeg_rf.yaml              Bonn EEG binary seizure detection (Random Forest, 5-fold grouped CV)
    eeg_logreg.yaml          Bonn EEG binary seizure detection (Logistic Regression, 5-fold grouped CV)
    eeg_cnn.yaml             Bonn EEG binary seizure detection (1D CNN, 5-fold grouped CV)
    eeg_rf_5class.yaml       Bonn EEG 5-class classification (Random Forest, 80/20 group holdout)
    eeg_cnn_5class.yaml      Bonn EEG 5-class classification (1D CNN, 80/20 group holdout)
    ecg_rf.yaml              MIT-BIH ECG (Random Forest, 57 base, DS1 weights, DS1->DS2)
    ecg_rf_plain.yaml        MIT-BIH ECG baseline (Random Forest, 57 base, plain argmax, DS1->DS2)
    ecg_rf_ds1_cv.yaml       MIT-BIH ECG (Random Forest, 57 base, 5-fold CV on DS1)
    ecg_rf_rich*.yaml        MIT-BIH ECG (Random Forest, 90 rich features, DS1 CV & DS1->DS2)
    ecg_logreg_rich*.yaml    MIT-BIH ECG (Logistic Regression, 90 rich features, DS1 CV & DS1->DS2)
    ecg_hist_gb_rich*.yaml   MIT-BIH ECG (HistGradientBoosting balanced, 90 rich, DS1 CV & DS1->DS2)
    ecg_cnn.yaml             MIT-BIH ECG (Hybrid 1D CNN 2ch + 15 RR, DS1->DS2)
    heart_logreg.yaml        UCI Cleveland heart disease (Logistic Regression, 5-fold CV)
    heart_rf.yaml            UCI Cleveland heart disease (Random Forest, 5-fold CV)
app/                         Multi-tab Streamlit EEG + ECG demo (educational demo only)
notebooks/                   data exploration, features, modeling, evaluation
tests/                       pytest suite (runs on synthetic data without raw datasets)
scripts/
    health_check.py          end-to-end project health check
    make_figures.py          generates EEG README figures from out-of-fold predictions
    make_ecg_figures.py      generates ECG beat, benchmark, and DS2 confusion figures
    select_ecg_weights.py    DS1-only patient-grouped OOF grid search for ECG decision weights
    ablate_eeg_gamma.py      Bonn EEG gamma-band ablation across grouped CV
models/                      trained EEG and DS1-only ECG demo models
requirements.txt             pinned direct runtime dependencies
requirements-dev.txt         pinned development/test dependency (pytest)
```

## Quick start

Requires Python `>=3.12`.

```
git clone https://github.com/TahaAbbasi211/biomed-ml.git
cd biomed-ml
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
# Optional, for 1D CNN / Hybrid CNN models (cnn1d):
pip install -e ".[dl]"
```

The raw EEG and ECG data are not included in git (`data/heart/heart.csv` is
included). For Bonn EEG, download the five zip files (`Z`, `O`, `N`, `F`, `S`)
from the University of Bonn, Department of Epileptology, and extract them so
each folder contains `.mat` files:

```
data/eeg/raw/Z/  data/eeg/raw/O/  data/eeg/raw/N/
data/eeg/raw/F/  data/eeg/raw/S/
```

Folder to label mapping: S=1 (seizure), F=2, N=3, O=4, Z=5.
For MIT-BIH ECG, place the WFDB records (`.hea`, `.dat`, `.atr`) in
`data/ecg/mitdb/`.

Run experiments, compare saved results, train the final EEG demo model,
start the app, and run the synthetic test suite:

```
python -m biomed.pipeline configs/eeg_rf.yaml
python -m biomed.compare
python -m biomed.train configs/eeg_rf.yaml
python -m biomed.train configs/ecg_hist_gb_rich_ds1_cv.yaml
streamlit run app/streamlit_app.py
python -m pytest -q
```

Results of an experiment are written to `outputs/<experiment>/` (`folds.csv` and
`summary.json`). The repository includes trained demo models in `models/`
(`eeg_random_forest.joblib` and DS1-only `ecg_hist_gb_rich_ds1_cv.joblib`, built
with scikit-learn 1.9.1); if they fail to load with another version, retrain
them with `python -m biomed.train`. The app can also be used without the raw
data through its upload tabs.

## Extending the framework

| To add | Do this |
|---|---|
| An experiment | add a YAML file to `configs/` (use `model.params` to override model defaults) |
| A model | add one `**kw` factory entry to `MODELS` in `models/sklearn_models.py` |
| A feature set | add a class in `features/` (set `is_stateful = True` and `fit()` for fold-safe state) and register it in `FEATURES` in `pipeline.py` |
| A dataset | add a class in `datasets/` and register it in `DATASETS` in `pipeline.py` |

## Limitations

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

## Roadmap

- [x] Add the heart disease (tabular) and ECG modules from my earlier projects
- [x] Report variability across folds and repeated splits
- [x] Add a 1D CNN model and compare it with the classical models

## Data and citation

Andrzejak RG, Lehnertz K, Mormann F, Rieke C, David P, Elger CE (2001).
Indications of nonlinear deterministic and finite-dimensional structures in
time series of brain electrical activity: Dependence on recording region and
brain state. Physical Review E 64, 061907.

Moody GB, Mark RG (2001). The impact of the MIT-BIH Arrhythmia Database.
IEEE Engineering in Medicine and Biology Magazine 20(3), 45-50.
