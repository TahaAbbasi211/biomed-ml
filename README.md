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
| Random forest (`configs/eeg_rf.yaml`) | 0.9748 ± 0.0192 | 0.9312 ± 0.0530 | 0.9443 ± 0.0448 | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Logistic regression (`configs/eeg_logreg.yaml`) | 0.9673 ± 0.0207 | 0.8940 ± 0.0671 | 0.9526 ± 0.0427 | 0.9217 ± 0.0491 | 0.9915 ± 0.0090 |

The difference between Random forest and Logistic regression is within the fold
standard deviation across all metrics (F1 `0.9376 ± 0.0475` vs.
`0.9217 ± 0.0491`, ROC-AUC `0.9951 ± 0.0060` vs. `0.9915 ± 0.0090`, accuracy
`0.9748 ± 0.0192` vs. `0.9673 ± 0.0207`).

Accuracy alone is misleading here: a model that always answers "no seizure"
already gets 0.80 accuracy with zero recall. A 5-class group holdout baseline
(`configs/eeg_rf_5class.yaml`, 80/20 recording split, seed 42) reaches 0.7543
accuracy and 0.7345 macro-F1 across all 5 classes.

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
AAMI labels N, S, V, F (Q/unclassifiable dropped), and converted into 57
features (`ECGBeatFeatures`). Evaluation follows the inter-patient split of
de Chazal et al. (2004): train on DS1 (22 patients, 50,969 beats) and evaluate
once on unseen DS2 patients (22 patients, 49,661 beats).

| Split | Patients | Total beats | N (0) | S (1) | V (2) | F (3) |
|---|---:|---:|---:|---:|---:|---:|
| DS1 (train / CV) | 22 | 50,969 | 45,824 | 943 | 3,788 | 414 |
| DS2 (test holdout) | 22 | 49,661 | 44,218 | 1,836 | 3,219 | 388 |

**Why class F is excluded from `macro_labels`:** Fusion beats (F) make up under
1% of DS1 (`414 / 50,969`, 0.81%), and ~90% of DS1 F beats (`372 / 414`) come
from a single patient (record 208). Because patient-generalizable F prediction
is not feasible from these counts, `macro_labels` is set to `[0, 1, 2]` (N, S, V)
across `configs/ecg_rf.yaml`, `configs/ecg_rf_plain.yaml`, and
`configs/ecg_rf_ds1_cv.yaml`.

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

On DS1 5-fold patient-grouped CV with plain argmax (`configs/ecg_rf_ds1_cv.yaml`),
`ecg_rf` scores `0.8990 ± 0.0656` accuracy and `0.6510 ± 0.1585` macro-F1 over
`[N, S, V]` (N F1 `0.9446 ± 0.0381`, S F1 `0.3146 ± 0.3533`, V F1 `0.6939 ± 0.1776`).

Final DS2 evaluation (DS1 -> DS2 holdout, `macro_labels: [0, 1, 2]`):

| Decision rule | Config | Accuracy | Macro-F1 (N, S, V) | F1 N (44,218) | F1 S (1,836) | F1 V (3,219) |
|---|---|---:|---:|---:|---:|---:|
| Plain argmax | `configs/ecg_rf_plain.yaml` | 0.8816 | 0.6702 | 0.9341 | 0.1701 | 0.9065 |
| Weighted (`[1.0, 1.0, 0.75, 0.0]`) | `configs/ecg_rf.yaml` | 0.9275 | 0.6818 | 0.9622 | 0.1701 | 0.9130 |

The weighted rule improves `[N, S, V]` macro-F1 by only `0.0116` (`0.6818` vs.
`0.6702`), and most of the gain comes from `F = 0` moving beats from F to N:
plain argmax predicts 2,623 DS2 beats as F, of which 2,413 are truly N (under
the weighted rule, 2,487 of those 2,623 beats move to N, including 2,356 true
N beats). F1 for class S rounds to `0.1701` in both rows by coincidence rather
than identical predictions: downweighting V (`0.75`) and zeroing F (`0.0`)
moves 58 beats into S (41 from V and 17 from F), changing S counts from
TP = 290, FP = 1,284, FN = 1,546 (precision `0.1842`, recall `0.1580`,
F1 = `0.170088`) to TP = 295, FP = 1,337, FN = 1,541 (precision `0.1808`,
recall `0.1607`, F1 = `0.170127`), where the precision drop and recall gain
offset in the harmonic mean.

> [!NOTE]
> The ECG model in this repository (**Random Forest**, 57 features) is a
> separate benchmark implementation and is different from the BioVanta website
> model (**HistGradientBoosting**, 84 features, v3.1.0), which lives in the
> [BioVanta website](https://biovanta.ir/en/).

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
2. Feature extractors turn each segment or beat into a feature matrix:
   - EEG: 10 time-domain statistics (`StatsFeatures`) + 11 Welch spectral
     features (`BandPowerFeatures`) = 21 features
   - ECG: 5 R-R interval features + 12 morphological features + 40 normalized
     shape samples (`ECGBeatFeatures`) = 57 features
3. A scikit-learn model (with optional preprocessing pipeline and per-class
   decision weights) is trained and evaluated with group-aware cross validation
   or a group holdout split.
4. A Streamlit app (`app/streamlit_app.py`) loads the trained EEG demo model
   and reports a model score for an uploaded signal or a local sample.

## Project structure

```
.github/workflows/
    tests.yml                CI workflow running pytest on push and pull_request
src/biomed/
    datasets/                one class per dataset (BaseDataset contract)
    features/                one class per feature extractor
    models/                  model registry and WeightedDecisionClassifier
    evaluation/              group-aware CV, holdout, metrics, binary & multiclass OOF
    preprocessing.py         fold-safe preprocessors (heart_tabular, standard_scaler)
    pipeline.py              runs an experiment described by a YAML config
    compare.py               compares saved experiment summaries in outputs/
    train.py                 trains the final model on all data
    inference.py             parsing, segmentation, and model-agnostic predict_proba helpers
configs/
    eeg_rf.yaml              Bonn EEG binary seizure detection (Random Forest, 5-fold grouped CV)
    eeg_logreg.yaml          Bonn EEG binary seizure detection (Logistic Regression, 5-fold grouped CV)
    eeg_rf_5class.yaml       Bonn EEG 5-class classification (Random Forest, 80/20 group holdout)
    ecg_rf.yaml              MIT-BIH ECG (Random Forest, DS1-selected decision weights, DS1->DS2)
    ecg_rf_plain.yaml        MIT-BIH ECG baseline (Random Forest, plain argmax, DS1->DS2)
    ecg_rf_ds1_cv.yaml       MIT-BIH ECG (Random Forest, 5-fold patient-grouped CV on DS1)
    heart_logreg.yaml        UCI Cleveland heart disease (Logistic Regression, 5-fold CV)
    heart_rf.yaml            UCI Cleveland heart disease (Random Forest, 5-fold CV)
app/                         Streamlit EEG demo (educational demo only)
notebooks/                   data exploration, features, modeling, evaluation
tests/                       pytest suite (runs on synthetic data without raw datasets)
scripts/
    health_check.py          end-to-end project health check
    make_figures.py          generates README figures from out-of-fold predictions
    select_ecg_weights.py    DS1-only patient-grouped OOF grid search for ECG decision weights
    ablate_eeg_gamma.py      Bonn EEG gamma-band ablation across grouped CV
models/                      trained EEG demo model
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
streamlit run app/streamlit_app.py
python -m pytest -q
```

Results of an experiment are written to `outputs/<experiment>/` (`folds.csv` and
`summary.json`). The repository includes a trained EEG model in `models/`
(scikit-learn 1.9.1); if it fails to load with another version, retrain it with
`python -m biomed.train configs/eeg_rf.yaml`. The app can also be used without
the raw data through its upload option.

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

- Class S (supraventricular) is the weakest class: F1 = 0.1701 on DS2 (recall
  0.1607 with the weighted rule, 0.1580 with plain argmax), so the model
  should not be considered usable for S detection.
- The final demo model is trained on all data, so its score on this dataset
  says nothing about performance. Use the cross-validation table above.
- These benchmark datasets (clean short EEG segments, single-lead MIT-BIH beats,
  303-patient Cleveland cohort) are much simpler than prospective clinical
  deployment; nothing here is clinically validated.

## Roadmap

- [x] Add the heart disease (tabular) and ECG modules from my earlier projects
- [x] Report variability across folds and repeated splits
- [ ] Add a 1D CNN model and compare it with the classical models

## Data and citation

Andrzejak RG, Lehnertz K, Mormann F, Rieke C, David P, Elger CE (2001).
Indications of nonlinear deterministic and finite-dimensional structures in
time series of brain electrical activity: Dependence on recording region and
brain state. Physical Review E 64, 061907.

Moody GB, Mark RG (2001). The impact of the MIT-BIH Arrhythmia Database.
IEEE Engineering in Medicine and Biology Magazine 20(3), 45-50.
