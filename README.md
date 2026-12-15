# biomed-ml

[![Tests](https://github.com/TahaAbbasi211/biomed-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/TahaAbbasi211/biomed-ml/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An extensible machine learning framework for biomedical data. Datasets,
feature extractors, models and experiments are separate modules, and an
experiment is just a small YAML file. Includes modules for Bonn EEG seizure
detection, MIT-BIH ECG heartbeat arrhythmia classification, and UCI Cleveland
heart disease prediction.

![Streamlit demo](docs/app.png)

## Results summary

All benchmarks use group-aware or patient-disjoint splits (never trained demo
models). Full benchmark tables, protocol details, and figures live in
[docs/EEG.md](docs/EEG.md), [docs/ECG.md](docs/ECG.md), and the model cards.

### Seizure vs. non-seizure EEG (Bonn, 5-fold `StratifiedGroupKFold`, seed 42)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| 1D CNN (`configs/eeg_cnn.yaml`) | 0.9794 ± 0.0176 | 0.9507 ± 0.0411 | 0.9951 ± 0.0059 |
| Random forest (`configs/eeg_rf.yaml`) | 0.9748 ± 0.0192 | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Logistic regression (`configs/eeg_logreg.yaml`) | 0.9673 ± 0.0207 | 0.9217 ± 0.0491 | 0.9915 ± 0.0090 |

See [docs/EEG.md](docs/EEG.md) for precision/recall, the 5-class group holdout,
and the leakage check (`0.9376 ± 0.0475` grouped vs. `0.9580` leaky split).

#### Interictal vs. ictal EEG (intracranial Bonn subsets, 5-fold grouped CV)

Removing the healthy scalp sets (`O`, `Z`) isolates the harder intracranial
separation (`S vs {F, N}`, 300 recordings) and focal epileptogenic separation
(`S vs F`, 200 recordings), where `EEGComplexityFeatures` (28 total features)
cuts epileptogenic false positives (`F: 4.43% -> 3.78%` on `S vs {F, N}`) and
beats the 1D CNN on `S vs F`:

| Subset & Model | Config | Accuracy | F1 | ROC-AUC |
|---|---|---:|---:|---:|
| `S vs {F, N}` · 1D CNN | `configs/eeg_interictal_cnn.yaml` | 0.9735 ± 0.0095 | 0.9606 ± 0.0137 | 0.9957 ± 0.0030 |
| `S vs {F, N}` · RF (28 +complexity) | `configs/eeg_interictal_rf_complexity.yaml` | 0.9709 ± 0.0102 | 0.9568 ± 0.0141 | 0.9967 ± 0.0021 |
| `S vs {F, N}` · RF (21 base) | `configs/eeg_interictal_rf.yaml` | 0.9619 ± 0.0098 | 0.9433 ± 0.0141 | 0.9943 ± 0.0030 |
| `S vs F` · RF (28 +complexity) | `configs/eeg_focal_rf_complexity.yaml` | 0.9683 ± 0.0178 | 0.9683 ± 0.0178 | 0.9955 ± 0.0050 |
| `S vs F` · RF (21 base) | `configs/eeg_focal_rf.yaml` | 0.9620 ± 0.0164 | 0.9621 ± 0.0164 | 0.9941 ± 0.0057 |
| `S vs F` · 1D CNN | `configs/eeg_focal_cnn.yaml` | 0.9585 ± 0.0252 | 0.9582 ± 0.0256 | 0.9930 ± 0.0066 |

See [docs/EEG.md](docs/EEG.md), [interictal analysis](docs/eeg_interictal_comparison.png),
and [docs/eeg_interictal_summary.json](docs/eeg_interictal_summary.json) for
all 6 models and the per-set false-positive breakdown (`Z`, `O`, `N`, `F`).

### ECG arrhythmia classification (MIT-BIH `DS1 -> DS2`, 22 unseen patients)

| Model & Features | Config | Accuracy | Macro-F1 (N, S, V) | F1 N (44,218) | F1 S (1,836) | F1 V (3,219) |
|---|---|---:|---:|---:|---:|---:|
| `ecg_rf` weighted (57 base) | `configs/ecg_rf.yaml` | 0.9275 | 0.6818 | 0.9622 | 0.1701 | 0.9130 |
| `ecg_rf` (90 rich) | `configs/ecg_rf_rich.yaml` | 0.9372 | 0.7019 | 0.9665 | 0.1970 | 0.9423 |
| `hist_gb` balanced (90 rich) | `configs/ecg_hist_gb_rich.yaml` | 0.9370 | 0.7031 | 0.9666 | 0.1879 | 0.9549 |
| Hybrid 1D CNN (2ch + 15 RR) | `configs/ecg_cnn.yaml` | 0.9105 | 0.7306 | 0.9514 | 0.3179 | 0.9225 |
| `ecg_rf` dual-lead (`171 dual rich`) | `configs/ecg_rf_dual_rich.yaml` | 0.9450 | 0.7089 | 0.9708 | 0.2023 | 0.9536 |
| Hybrid 1D CNN calibrated (2ch + 15 RR) | `configs/ecg_cnn_calibrated.yaml` | 0.9337 | 0.7442 | 0.9640 | 0.3280 | 0.9405 |

See [docs/ECG.md](docs/ECG.md) for the full DS2 & Stage B tables (including
calibration `ECE`/`Brier`, dual-lead comparisons, and [Stage B curves](docs/ecg_stage_b_calibration_pr.png)),
DS1 5-fold CV comparison, and DS1 weight selection (`docs/ecg_weights_ds1.json`,
`docs/ecg_stage_b_ds1.json`).

### Heart disease (UCI Cleveland, 303 patients, 5-fold `StratifiedKFold`, seed 42)

| Model | Config | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic regression | `configs/heart_logreg.yaml` | 0.8415 ± 0.0451 | 0.8498 ± 0.0645 | 0.7979 ± 0.0851 | 0.8206 ± 0.0554 | 0.9139 ± 0.0240 |
| Random forest | `configs/heart_rf.yaml` | 0.8449 ± 0.0246 | 0.8421 ± 0.0529 | 0.8201 ± 0.0438 | 0.8292 ± 0.0239 | 0.9134 ± 0.0249 |

## Explainability

Permutation importance is computed strictly on held-out data (validation folds
for EEG and Heart; unseen `DS2` patients for the DS1-trained ECG model):

- **EEG (RF, 5-fold grouped CV):** `line_length` (`0.2142 ± 0.1165` F1 drop) and
  `std` (`0.0296 ± 0.0276`) dominate 5-set seizure detection; on the harder
  **intracranial `S vs {F, N}`** task with 28 features, scale-invariant
  `hjorth_complexity` (`0.0660 ± 0.0367` F1 drop) overtakes `line_length`
  (`0.0071 ± 0.0108`) while cutting false alarms in both `F` (`4.43% -> 3.78%`)
  and `N` (`1.91% -> 1.26%`) —
  [EEG importance](docs/explain_eeg_importance.png),
  [Interictal analysis](docs/eeg_interictal_comparison.png),
  [EEG model card](docs/model_card_eeg.md).
- **ECG (HistGB 90-rich, DS1 -> unseen DS2):** `prev_rr_rel` (`0.0368 ± 0.0009`),
  `tmpl_corr` (`0.0128 ± 0.0014`), and `prev_rr` (`0.0122 ± 0.0011`) drive
  overall `[N, S, V]` macro-F1; for the weakest **Class S**, `prev_rr_rel`
  (`0.1084 ± 0.0033` F1 drop) and `prev_rr` (`0.0350 ± 0.0034`) dominate —
  [ECG importance](docs/explain_ecg_importance.png),
  [ECG Class S importance](docs/explain_ecg_class_S.png),
  [ECG model card](docs/model_card_ecg.md).
- **Heart (RF, 5-fold CV):** `ca` (`0.0831 ± 0.0200`), `cp` (`0.0494 ± 0.0067`),
  and `thal` (`0.0414 ± 0.0328`) rank highest —
  [Heart importance](docs/explain_heart_importance.png),
  [Heart model card](docs/model_card_heart.md).
- Machine-readable top features: [docs/explain_summary.json](docs/explain_summary.json).

## Uncertainty & nested hyperparameter tuning

Nested CV (`5 × 3` outer/inner folds) separates hyperparameter tuning from
outer evaluation, and cluster bootstrap (`2,000` replicates resampling
patients/recordings rather than single beats/segments) quantifies true cohort
uncertainty across all three datasets ([docs/nested_bootstrap_ci.png](docs/nested_bootstrap_ci.png),
[docs/nested_bootstrap_summary.json](docs/nested_bootstrap_summary.json)):

- **Clustering dramatically changes uncertainty widths:** Naive row bootstrap
  gives `0.0123` width for Bonn `S vs {F, N}` RF(28) F1 vs. **`0.0410` (`3.33×`)**
  when clustered by recording (`95% CI [0.9337, 0.9747]`). On MIT-BIH DS2
  (`HistGB 90 rich`, `49,661` beats from `22` unseen patients), patient clustering
  widens `Macro-F1` 95% CI by **`11.77×`** (`0.6442–0.7962` vs. naive
  `0.6967–0.7096`) and `Class S F1` by **`11.21×`** (`0.0455–0.4483` vs. naive
  `0.1701–0.2061`).
- **Paired clustered significance (`p`-values):** Adding `EEGComplexityFeatures`
  on Bonn `S vs {F, N}` improves RF F1 by `+0.0134` (`[+0.0061, +0.0219]`,
  `p = 0.0010`), and adding the 90 physiological ECG features lifts DS2 `ecg_rf`
  by `+0.0201` Macro-F1 (`p = 0.0090`) and `+0.0268` Class S F1 (`p = 0.0100`).
  On `22` unseen DS2 patients, `Hybrid 1D CNN calibrated` (`0.7442 [0.6792, 0.7871]`
  Macro-F1; `0.3280 [0.1581, 0.4270]` Class S F1) vs. `HistGB` (`p = 0.4438` on
  Class S) stays inconclusive because `n = 22` patients is small.
- **Nested CV tuning:** On UCI Heart (`configs/heart_logreg_nested.yaml`),
  regularization `C = 0.05` is chosen on all 5 outer folds and improves ROC-AUC
  to `0.9201 ± 0.0250` (`+0.0080` OOF, `p = 0.0370`), whereas Bonn nested RF
  (`configs/eeg_interictal_rf_nested.yaml`, `0.9566 ± 0.0159` F1) and MIT-BIH DS1
  nested RF (`0.7388 ± 0.1341` Macro-F1, `selection_gap = +0.0074`) confirm
  defaults are already near the outer optimum (see [docs/LIMITATIONS.md](docs/LIMITATIONS.md)).

## Quick start

Requires Python `>=3.12`.

```bash
git clone https://github.com/TahaAbbasi211/biomed-ml.git
cd biomed-ml
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
# Optional, for 1D CNN / Hybrid CNN models (cnn1d):
pip install -e ".[dl]"
# Optional, for TreeSHAP support on RandomForestClassifier:
pip install -e ".[explain]"
```

The raw EEG and ECG data are not included in git (`data/heart/heart.csv` is
included). Place Bonn EEG `.mat` files under `data/eeg/raw/{Z,O,N,F,S}/`
(S=1 seizure, F=2, N=3, O=4, Z=5) and MIT-BIH WFDB records (`.hea`, `.dat`,
`.atr`) under `data/ecg/mitdb/`.

```bash
python -m biomed.pipeline configs/eeg_rf.yaml
python -m biomed.compare
python -m biomed.train configs/eeg_rf.yaml
python -m biomed.train configs/ecg_hist_gb_rich_ds1_cv.yaml
python scripts/explain_models.py
streamlit run app/streamlit_app.py
python -m pytest -q
```

Results are written to `outputs/<experiment>/`. Trained demo bundles live in
`models/` (`eeg_random_forest.joblib` and DS1-only
`ecg_hist_gb_rich_ds1_cv.joblib`, built with scikit-learn 1.9.1); the app also
supports file upload without local raw datasets.

## Extending the framework

| To add | Do this |
|---|---|
| An experiment | add a YAML file to `configs/` (use `model.params` to override model defaults) |
| A model | add one `**kw` factory entry to `MODELS` in `models/sklearn_models.py` |
| A feature set | add a class in `features/` (set `is_stateful = True` and `fit()` for fold-safe state) and register it in `FEATURES` in `pipeline.py` |
| A dataset | add a class in `datasets/` and register it in `DATASETS` in `pipeline.py` |

## Documentation

- Detailed benchmarks: [Bonn EEG results](docs/EEG.md) · [MIT-BIH ECG results](docs/ECG.md)
- Model cards: [EEG model card](docs/model_card_eeg.md) · [ECG model card](docs/model_card_ecg.md) · [Heart model card](docs/model_card_heart.md)
- Caveats & ablations: [Limitations & EEG gamma ablation](docs/LIMITATIONS.md)
- Explainability & interictal summaries: [docs/explain_summary.json](docs/explain_summary.json) · [docs/eeg_interictal_summary.json](docs/eeg_interictal_summary.json)
- Nested CV & bootstrap CIs: [Uncertainty figure](docs/nested_bootstrap_ci.png) · [docs/nested_bootstrap_summary.json](docs/nested_bootstrap_summary.json)

## Roadmap

- [x] Add the heart disease (tabular) and ECG modules from my earlier projects
- [x] Report variability across folds and repeated splits
- [x] Add a 1D CNN model and compare it with the classical models
- [x] Improve ECG class S (second lead, threshold tuning, calibration)
- [x] Harder EEG task: interictal vs ictal
- [ ] Evaluate on CHB-MIT (patient-wise split)
- [x] Hyperparameter tuning with nested CV + bootstrap CIs

## Data and citation

Andrzejak RG, Lehnertz K, Mormann F, Rieke C, David P, Elger CE (2001).
Indications of nonlinear deterministic and finite-dimensional structures in
time series of brain electrical activity: Dependence on recording region and
brain state. Physical Review E 64, 061907.

Moody GB, Mark RG (2001). The impact of the MIT-BIH Arrhythmia Database.
IEEE Engineering in Medicine and Biology Magazine 20(3), 45-50.
