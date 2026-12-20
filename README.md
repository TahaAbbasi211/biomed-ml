# biomed-ml

[![Tests](https://github.com/TahaAbbasi211/biomed-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/TahaAbbasi211/biomed-ml/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An extensible machine learning framework for biomedical data. Datasets,
feature extractors, models and experiments are separate modules, and an
experiment is just a small YAML file. Includes modules for Bonn EEG & CHB-MIT
continuous scalp EEG seizure detection, MIT-BIH ECG heartbeat arrhythmia
classification, and UCI Cleveland heart disease prediction.

![Signal explorer showing one synthetic EEG window and its uncalibrated scores](docs/streamlit_explorer.png)

[Signal explorer guide](docs/STREAMLIT.md) · Inspect offline scores by window or beat,
or replay the causal processors on synthetic signals. The demo has no live device input.

## Results summary

Benchmarks use dataset-specific splits. Conventional MIT-BIH evaluation
shares one subject across training and testing. Protocol details appear in
[docs/EEG.md](docs/EEG.md), [docs/CHBMIT.md](docs/CHBMIT.md),
[docs/ECG.md](docs/ECG.md), and the model cards.

The [baseline audit](docs/audit/RESEARCH_AUDIT.md) documents the original
implementation. The [research roadmap](IMPLEMENTATION_PROGRESS.md) tracks
subsequent corrections and outstanding questions.

The [causal signal pilot](docs/CAUSAL_SIGNALS.md) adds stateful EEG and ECG
processors, explicit decision times and replay checks. The [timing and error
review](docs/CAUSAL_REVIEW.md) reports paced software latency, ECG misses
and paired EEG results. Low gain and flat channels can impair detection.
Historical bundles and the Streamlit scoring mode retain their offline preprocessing.

The [cross-patient study](docs/GENERALIZATION.md) compares causal EEG alerts
and end-to-end ECG classification on held-out development patients. It
reports raw signal shifts, patient variability and the trade-offs between
missed events, false alarms and beat classification. In the [follow-up
review](docs/GENERALIZATION_REVIEW.md), a causal adaptive tree rule detected
20/21 seizures with 2.73 false alarms/h. The revised ECG detector improved
pooled V recall but gains varied by patient. Both are development results.

The [patient-level statistical analysis](docs/PATIENT_STATISTICS.md) separates
uncertainty in held-out predictions from variation across 48 new fits.
The [statistical review](docs/STATISTICAL_REVIEW.md) found that one person
accounted for both additional seizure detections over the fixed tree.
None of the seven tested effects passed the adjusted .05 threshold.

The [external pilot](docs/EXTERNAL_VALIDATION.md) evaluated the frozen
rules on separate acquisitions. The EEG model missed all four Siena
seizures. INCART four-class ECG macro-F1 was .546 pooled and .423 with
equal patient weight. These results do not support clinical deployment.
The [failure analysis](docs/EXTERNAL_REVIEW.md) traced all four misses
to low raw EEG scores. Of 680 matched INCART beats called F with scores
of .99 or higher, 640 were incorrect.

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

### Sampled scalp EEG windows (CHB-MIT, 10 patients, 5-fold patient-wise CV)

Across `10` distinct pediatric CHB-MIT subjects (`4,037` 4-second 18-channel
windows, `9.09%` ictal rate, `chb21` duplicate of `chb01` excluded), strict
**patient-wise** `StratifiedGroupKFold` shows how much harder cross-patient
scalp EEG is than Bonn (`2,000` patient-clustered bootstrap replicates for
OOF CIs):

| Model | Config | Accuracy | F1 | ROC-AUC (CV) | OOF ROC-AUC [95% CI] | OOF PR-AUC |
|---|---|---:|---:|---:|---|---:|
| Logistic regression (52 feat) | `configs/chbmit_logreg.yaml` | 0.7854 ± 0.1615 | 0.4116 ± 0.2065 | 0.8090 ± 0.1771 | 0.7738 `[0.6628, 0.9093]` | 0.4531 |
| Random forest (52 feat) | `configs/chbmit_rf.yaml` | 0.9008 ± 0.0731 | 0.5324 ± 0.1608 | 0.8685 ± 0.0950 | 0.8565 `[0.7970, 0.9322]` | 0.5545 |
| HistGB balanced (52 feat) | `configs/chbmit_hist_gb.yaml` | 0.8965 ± 0.0719 | 0.5147 ± 0.1837 | 0.8472 ± 0.1185 | 0.8303 `[0.7583, 0.9226]` | 0.4942 |
| 1D CNN (18ch waveform) | `configs/chbmit_cnn.yaml` | 0.6746 ± 0.2562 | 0.3800 ± 0.1817 | 0.8833 ± 0.0837 | 0.8037 `[0.7453, 0.8870]` | 0.4330 |

Ignoring patient splits with naive random CV inflates F1 by **`+0.3163`** (RF:
`0.5324 -> 0.8487`) and **`+0.3426`** (HistGB: `0.5147 -> 0.8573`), while
Leave-One-Patient-Out RF spans from `chb22` (`F1 = 0.9254`) down to `chb18`
(`F1 = 0.0909`) — see [docs/CHBMIT.md](docs/CHBMIT.md),
[CHB-MIT analysis](docs/chbmit_analysis.png), and
[docs/chbmit_summary.json](docs/chbmit_summary.json).

The separate [offline event pilot](docs/CHBMIT_EVENTS.md) scores all complete
windows across 30 recordings, including ten with no declared seizures.
It reports misses, false notifications, time in warning, nominal delay and
patient-level uncertainty over 29.27 hours of discontinuous exposure.
The [error review](docs/CHBMIT_EVENT_REVIEW.md) examines missed events,
signal quality flags and the impact of requiring consecutive high scores.

### ECG arrhythmia classification (MIT-BIH, conventional DS1 → DS2)

DS2 has 22 records from 22 subjects. Only 21 are unseen in DS1 because
records 201 and 202 belong to one person. Historical DS2 scores below
include record 202. [Strict evaluation](docs/ECG_STRICT.md) keeps DS1
fixed and excludes 202 from testing. HistGB achieves 0.6987 N/S/V macro-F1
on 47,527 beats from 21 unseen subjects. Earlier class F weight design
involved DS2 exposure. [Nested DS1 calibration](docs/ECG_CALIBRATION.md)
uses fresh inner predictions for each outer training population. The
historical Stage B DS1 tuning scores reused dependent predictions.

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

Permutation importance uses validation folds for EEG and Heart and
conventional DS2 recordings for the ECG demo.

- **EEG (RF, 5-fold grouped CV):** `line_length` (`0.2142 ± 0.1165` F1 drop) and
  `std` (`0.0296 ± 0.0276`) dominate 5-set seizure detection; on the harder
  **intracranial `S vs {F, N}`** task with 28 features, scale-invariant
  `hjorth_complexity` (`0.0660 ± 0.0367` F1 drop) overtakes `line_length`
  (`0.0071 ± 0.0108`) while cutting false alarms in both `F` (`4.43% -> 3.78%`)
  and `N` (`1.91% -> 1.26%`) —
  [EEG importance](docs/explain_eeg_importance.png),
  [Interictal analysis](docs/eeg_interictal_comparison.png),
  [EEG model card](docs/model_card_eeg.md).
- **CHB-MIT scalp EEG (RF, 5-fold patient-wise CV):** `log_line_length_mean`
  (`0.0467 ± 0.0149` ROC-AUC drop), `log_rms_mean` (`0.0175 ± 0.0117`), and
  `log_line_length_q90` (`0.0118 ± 0.0082`) lead held-out cross-patient
  permutation importance —
  [CHB-MIT analysis](docs/chbmit_analysis.png),
  [CHB-MIT model card](docs/model_card_chbmit.md).
- **ECG (HistGB 90-rich, DS1 -> conventional DS2):** `prev_rr_rel` (`0.0368 ± 0.0009`),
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
  (`HistGB 90 rich`, `49,661` beats from `22` subjects including one shared with DS1), patient clustering
  widens `Macro-F1` 95% CI by **`11.77×`** (`0.6442–0.7962` vs. naive
  `0.6967–0.7096`) and `Class S F1` by **`11.21×`** (`0.0455–0.4483` vs. naive
  `0.1701–0.2061`).
- **Paired clustered significance (`p`-values):** Adding `EEGComplexityFeatures`
  on Bonn `S vs {F, N}` improves RF F1 by `+0.0134` (`[+0.0061, +0.0219]`,
  `p = 0.0010`), and adding the 90 physiological ECG features lifts DS2 `ecg_rf`
  by `+0.0201` Macro-F1 (`p = 0.0090`) and `+0.0268` Class S F1 (`p = 0.0100`).
  On `22` conventional DS2 subjects, `Hybrid 1D CNN calibrated` (`0.7442 [0.6792, 0.7871]`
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
(S=1 seizure, F=2, N=3, O=4, Z=5), MIT-BIH WFDB records (`.hea`, `.dat`,
`.atr`) under `data/ecg/mitdb/`, or fetch the 10-patient CHB-MIT cohort to
`data/chbmit/` via `python scripts/download_chbmit.py --workers 2`.

```bash
python -m biomed.pipeline configs/eeg_rf.yaml
python -m biomed.pipeline configs/chbmit_rf.yaml
python -m biomed.compare
python -m biomed.train configs/eeg_rf.yaml
python -m biomed.train configs/ecg_hist_gb_rich_ds1_cv.yaml
python scripts/explain_models.py
python scripts/eval_chbmit.py
python -m streamlit run app/streamlit_app.py
python -m pytest -q
```

Training refuses to overwrite an existing bundle. Skip the training commands
when using the supplied demos. Standard outputs live in `outputs/<experiment>/`.
New pipeline runs require an unused directory. Pass `--output-dir` to choose
a fresh parent. See [reproducibility and installation](docs/REPRODUCIBILITY.md)
for wheel checks, cache behavior and exact replay. Run manifests and
configuration snapshots are local research artifacts.

The historical `models/eeg_random_forest.joblib` and
`models/ecg_hist_gb_rich_ds1_cv.joblib` lack verified training manifests. The app also
supports synthetic examples and bounded numeric uploads without local raw datasets.
Local record browsing requires explicit opt-in on a private server.

## Extending the framework

| To add | Do this |
|---|---|
| An experiment | add a YAML file to `configs/` (use `model.params` to override model defaults) |
| A model | add one `**kw` factory entry to `MODELS` in `models/sklearn_models.py` |
| A feature set | add a class in `features/` (set `is_stateful = True` and `fit()` for fold-safe state) and register it in `FEATURES` in `pipeline.py` |
| A dataset | add a class in `datasets/` and register it in `DATASETS` in `pipeline.py` |

## Documentation

- Detailed benchmarks: [Bonn EEG results](docs/EEG.md) · [CHB-MIT scalp EEG results](docs/CHBMIT.md) · [MIT-BIH ECG results](docs/ECG.md)
- Model cards: [EEG model card](docs/model_card_eeg.md) · [CHB-MIT model card](docs/model_card_chbmit.md) · [ECG model card](docs/model_card_ecg.md) · [Heart model card](docs/model_card_heart.md)
- Caveats & ablations: [Limitations & EEG gamma ablation](docs/LIMITATIONS.md)
- Explainability & interictal summaries: [docs/explain_summary.json](docs/explain_summary.json) · [docs/eeg_interictal_summary.json](docs/eeg_interictal_summary.json) · [docs/chbmit_summary.json](docs/chbmit_summary.json)
- Nested CV & bootstrap CIs: [Uncertainty figure](docs/nested_bootstrap_ci.png) · [docs/nested_bootstrap_summary.json](docs/nested_bootstrap_summary.json)

## Roadmap

- [x] Add the heart disease (tabular) and ECG modules from my earlier projects
- [x] Report variability across folds and repeated splits
- [x] Add a 1D CNN model and compare it with the classical models
- [x] Improve ECG class S (second lead, threshold tuning, calibration)
- [x] Harder EEG task: interictal vs ictal
- [x] Evaluate on CHB-MIT (patient-wise split)
- [x] Hyperparameter tuning with nested CV + bootstrap CIs

## Data and citation

Andrzejak RG, Lehnertz K, Mormann F, Rieke C, David P, Elger CE (2001).
Indications of nonlinear deterministic and finite-dimensional structures in
time series of brain electrical activity: Dependence on recording region and
brain state. Physical Review E 64, 061907.

Moody GB, Mark RG (2001). The impact of the MIT-BIH Arrhythmia Database.
IEEE Engineering in Medicine and Biology Magazine 20(3), 45-50.

Shoeb A (2009). Application of Machine Learning to Epileptic Seizure Onset
Detection and Treatment. PhD Thesis, Massachusetts Institute of Technology.

Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG,
Mietus JE, Moody GB, Peng C-K, Stanley HE (2000). PhysioBank, PhysioToolkit,
and PhysioNet: Components of a New Research Resource for Complex Physiologic
Signals. Circulation 101(23):e215-e220.
