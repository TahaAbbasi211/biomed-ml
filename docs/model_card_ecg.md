# Model Card: MIT-BIH ECG Arrhythmia Classification (`mitbih`)

Back to [README](../README.md) · [Detailed ECG Results](ECG.md) · [Limitations](LIMITATIONS.md)

## Intended use

Research and educational benchmarking of AAMI beat classification and local
beat inspection. The conventional DS1 → DS2 split shares one subject across
records 201 and 202. [Strict evaluation](ECG_STRICT.md) retains DS1 and
tests 21 unseen subjects. HistGB N/S/V macro-F1 is 0.6987 on that subset.
All historical DS2 tables and plots below use the original 22 test records.

## NOT intended use

- **Not clinically validated and not a medical device.**
- Do not use for clinical ECG diagnosis, arrhythmia screening, automated alert
  triage, or patient care decisions.
- Especially **unsuitable for supraventricular ectopic (Class S) screening** in
  clinical practice, where conventional DS2 F1 remains low (`0.1879` for the
  saved `HistGradientBoosting` demo bundle; `0.3179` for Hybrid 1D CNN).

## Data

- **Source:** MIT-BIH Arrhythmia Database (`data/ecg/mitdb/`, sampled at
  `360 Hz`, primary lead `MLII` with optional complementary precordial lead
  `'V1'`/`'V2'`/`'V4'`/`'V5'` via `extra_leads=["secondary"]`).
- **Exclusions & split:** 44 non-paced records (4 paced records `102`, `104`,
  `107`, `217` excluded per AAMI), partitioned by record per de Chazal
  et al. (2004). There are 43 distinct subjects across the two sets.
  - `DS1` (22 patients, **50,969** beats): `101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230`
  - `DS2` (22 subjects, 21 unseen, **49,661** beats): `100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`
- **AAMI classes (`N, S, V, F`; `Q`/unclassifiable dropped):**

| Split | Patients | Total beats | N (0) | S (1) | V (2) | F (3) |
|---|---:|---:|---:|---:|---:|---:|
| DS1 (train / CV) | 22 | 50,969 | 45,824 | 943 | 3,788 | 414 |
| DS2 (test holdout) | 22 | 49,661 | 44,218 | 1,836 | 3,219 | 388 |

- **Citations:**
  - Moody GB, Mark RG (2001). The impact of the MIT-BIH Arrhythmia Database.
    *IEEE Engineering in Medicine and Biology Magazine* 20(3), 45-50.
  - de Chazal P, O'Dwyer M, Reilly RB (2004). Automatic classification of
    heartbeats using ECG morphology and heartbeat interval features.
    *IEEE Transactions on Biomedical Engineering* 51(7), 1196-1206.

## Preprocessing & features

- **Signal preprocessing (`MITBIHDataset`):** 3rd-order Butterworth bandpass
  filter (`0.5–40 Hz`), segmented around annotated R peaks (`90` samples before,
  `110` after = `200`-sample window, plus `prev_rr` and `next_rr` in samples).
- **Feature sets:**
  - `ECGBeatFeatures` (**57 features**): 5 R-R features (including per-record
    median normalization), 12 beat morphology stats, 40 subsampled beat shape
    points (`shape_0..shape_39`).
  - `ECGBeatRichFeatures` (**90 features**): 57 base + 10 local rhythm /
    prematurity context features (`ECGRhythmFeatures`, `local_window=11`) + 23
    per-record median template & P/QRS/ST-T regional morphology features
    (`tmpl_*`, `p_*`, `qrs_*`, `stt_*`, `resid_0..resid_8`).
  - `SignalWaveformFeatures` + `ECGRhythmFeatures` (**2ch × 200 + 15 RR**, or
    **4ch × 200 + 15 RR** with `extra_leads=["secondary"]`):
    median-centered beat waveform(s) and per-record median residual channel(s)
    standardized inside the training fold only, paired with 15 rhythm features.
  - `ECGBeatDualRichFeatures` (**171 features**, `configs/ecg_rf_dual_rich.yaml`):
    90 Lead-1 rich features + 75 Lead-2 morphology/shape/template features +
    6 cross-lead correlation and amplitude ratios (`xlead_*`).

## Models

- **`ecg_rf`:** `RandomForestClassifier(n_estimators=50, min_samples_leaf=5, class_weight="balanced", random_state=42)`,
  evaluated plain and with DS1-selected decision weights `[1.0, 1.0, 0.75, 0.0]`.
- **`logreg`:** `StandardScaler` + `LogisticRegression(max_iter=1000, class_weight="balanced")`.
- **`hist_gb` balanced (`configs/ecg_hist_gb_rich*.yaml`):**
  `HistGradientBoostingClassifier(class_weight="balanced", random_state=42)`.
  Historical fits use automatic sample-level stopping. The DS1 demo
  configuration is associated with `models/ecg_hist_gb_rich_ds1_cv.joblib`.
  The legacy bundle lacks verifiable training provenance.
- **Hybrid 1D CNN (`configs/ecg_cnn.yaml`, `configs/ecg_cnn_dual.yaml`, `configs/ecg_cnn_calibrated.yaml`):**
  `TorchCNN1DClassifier` combining 2- or 4-channel `Conv1d` + `BatchNorm1d` +
  `ReLU` + `MaxPool1d` + `AdaptiveAvgPool1d` with a 2-layer MLP on standardized
  15 rhythm features (`epochs=15`, `batch_size=256`, `lr=0.002`). Current
  training isolates subjects during stopping or disables validation explicitly
  if a safe split is impossible. Stage B calibrated variants wrap classifiers in
  `GroupAwareCalibratedClassifier` (group-aware internal CV sigmoid calibration
  fitted strictly inside DS1) and DS1-tuned `decision_weights`.

## Evaluation protocol

- **Model development / weight selection:** 5-fold patient-grouped CV
  (`StratifiedGroupKFold`, `seed=42`) strictly inside `DS1` (22 patients).
- **Conventional holdout** — Fit on 22 DS1 records (50,969 beats) and score
  22 DS2 records (49,661 beats). Record 202 shares a subject with DS1.
- **`macro_labels = [0, 1, 2]` (N, S, V):** Fusion beats (F) make up under 1%
  of DS1 (`414 / 50,969`, 0.81%), and ~90% of DS1 F beats (`372 / 414`) come from
  a single patient (record 208). This limits evidence for F generalization.
  The historical zero F weight was influenced by previous DS2 observations.
  The DS1 search optimized the other weights conditional on this policy.

## Results

### DS1 5-fold patient-grouped CV (`mean ± std`)

| Model & Features | Config | Accuracy | Macro-F1 (N, S, V) | F1 N | F1 S | F1 V |
|---|---|---:|---:|---:|---:|---:|
| `ecg_rf` (57 base) | `configs/ecg_rf_ds1_cv.yaml` | 0.8990 ± 0.0656 | 0.6510 ± 0.1585 | 0.9446 ± 0.0381 | 0.3146 ± 0.3533 | 0.6939 ± 0.1776 |
| `logreg` (90 rich) | `configs/ecg_logreg_rich_ds1_cv.yaml` | 0.8574 ± 0.0821 | 0.6319 ± 0.1735 | 0.9305 ± 0.0438 | 0.2572 ± 0.3716 | 0.7082 ± 0.1620 |
| `ecg_rf` (90 rich) | `configs/ecg_rf_rich_ds1_cv.yaml` | 0.9339 ± 0.0437 | 0.7335 ± 0.1339 | 0.9648 ± 0.0265 | 0.4170 ± 0.3449 | 0.8186 ± 0.1432 |
| `hist_gb` balanced (90 rich) | `configs/ecg_hist_gb_rich_ds1_cv.yaml` | 0.9466 ± 0.0293 | 0.7562 ± 0.1237 | 0.9734 ± 0.0176 | 0.4294 ± 0.3410 | 0.8658 ± 0.0777 |

### Conventional DS1 → DS2 holdout

| Model & Features | Config | Accuracy | Macro-F1 (N, S, V) | F1 N (44,218) | F1 S (1,836) | F1 V (3,219) |
|---|---|---:|---:|---:|---:|---:|
| `ecg_rf` plain (57 base) | `configs/ecg_rf_plain.yaml` | 0.8816 | 0.6702 | 0.9341 | 0.1701 | 0.9065 |
| `ecg_rf` weighted (57 base) | `configs/ecg_rf.yaml` | 0.9275 | 0.6818 | 0.9622 | 0.1701 | 0.9130 |
| `logreg` (90 rich) | `configs/ecg_logreg_rich.yaml` | 0.8553 | 0.6570 | 0.9186 | 0.1238 | 0.9286 |
| `ecg_rf` (90 rich) | `configs/ecg_rf_rich.yaml` | 0.9372 | 0.7019 | 0.9665 | 0.1970 | 0.9423 |
| `hist_gb` balanced (90 rich) | `configs/ecg_hist_gb_rich.yaml` | 0.9370 | 0.7031 | 0.9666 | 0.1879 | 0.9549 |
| Hybrid 1D CNN (2ch + 15 RR) | `configs/ecg_cnn.yaml` | 0.9105 | 0.7306 | 0.9514 | 0.3179 | 0.9225 |

### Stage B DS1 -> DS2 (second lead, calibration, DS1-tuned decision weights)

These are historical conventional results. The archived DS1 tuning analysis
re-split global OOF scores, creating an outer-fold dependency. The figure
below predates the [corrected DS1 protocol](ECG_CALIBRATION.md).

| Model & Stage B Addition | Config | Accuracy | Macro-F1 (N, S, V) | F1 N | F1 S | F1 V | DS2 ECE / ECE S |
|---|---|---:|---:|---:|---:|---:|---|
| `ecg_rf` dual-lead (`171 dual rich`) | `configs/ecg_rf_dual_rich.yaml` | 0.9450 | 0.7089 | 0.9708 | 0.2023 | 0.9536 | 0.0550 / 0.0249 |
| `hist_gb` balanced calibrated (`90 rich`) | `configs/ecg_hist_gb_rich_calibrated.yaml` | 0.9269 | 0.7033 | 0.9606 | 0.1907 | 0.9584 | 0.0273 / 0.0312 |
| Dual Hybrid 1D CNN (`4ch + 15 RR`, tuned) | `configs/ecg_cnn_dual.yaml` | 0.9256 | 0.7214 | 0.9597 | 0.2941 | 0.9105 | 0.0182 / 0.0536 |
| Hybrid 1D CNN calibrated (`2ch + 15 RR`, ensemble) | `configs/ecg_cnn_calibrated.yaml` | 0.9337 | 0.7442 | 0.9640 | 0.3280 | 0.9405 | 0.0194 / 0.0189 |

![Stage B calibration and PR curves](ecg_stage_b_calibration_pr.png)

## Explainability

![ECG overall macro-F1 importance on conventional DS2](explain_ecg_importance.png)
![ECG Class S importance on conventional DS2](explain_ecg_class_S.png)

Permutation importance (`n_repeats=5`, `seed=42`) was evaluated using the
historical `HistGradientBoostingClassifier` bundle
(`models/ecg_hist_gb_rich_ds1_cv.joblib`) on all 49,661 conventional DS2 beats
(see [explain_summary.json](explain_summary.json)):
- **Overall `[N, S, V]` macro-F1 (baseline `0.7031`):** Record-normalized
  pre-beat timing `prev_rr_rel` is the single largest driver (`0.0368 ± 0.0009`
  drop), followed by record-template correlation `tmpl_corr` (`0.0128 ± 0.0014`)
  and raw `prev_rr` (`0.0122 ± 0.0011`). Both rhythm and morphology
  contribute to this score.
- **Class S (Supraventricular, baseline `F1 = 0.1879`):** Pre-beat interval
  shortening dominates Class S detection even more strongly — permuting
  `prev_rr_rel` drops Class S F1 by `0.1084 ± 0.0033` (more than half of its
  total score), followed by `prev_rr` (`0.0350 ± 0.0034`), `tmpl_corr`
  (`0.0230 ± 0.0029`), and P-wave template deviation `p_diff_l2`
  (`0.0050 ± 0.0009`).
- TreeSHAP was skipped gracefully because `shap_tree_importance` restricts
  TreeExplainer to `RandomForestClassifier` (not `HistGradientBoostingClassifier`).

## Known limitations

- **Class S remains weak on conventional DS2:** The 57-feature RF baseline scores
  `F1 = 0.1701` on DS2, the 90-feature models reach `0.1879–0.1970`, dual-lead
  `ecg_rf` reaches `0.2023`, and the calibrated Hybrid 1D CNN ensemble reaches
  `0.3280` (`precision 0.3092`, `recall 0.3491`, `macro_f1 0.7442`; uncalibrated
  Hybrid CNN `0.3179`), which is still far from clinically usable. Single-lead
  (`MLII`) beat windows and noisy P-wave morphology often overlap with normal
  sinus beats, while 6 of 44 MIT-BIH records carry `V2`/`V4`/`V5` instead of `V1`
  as the second lead.
- **Offline record-level normalization assumption:** `ECGBeatFeatures`,
  `ECGRhythmFeatures`, `ECGBeatRichFeatures`, and
  `SignalWaveformFeatures(include_group_residual=True)` compute per-record
  median R-R intervals, centered local R-R windows, and/or per-record median
  templates. These require offline recording context. Conventional DS2 shares
  a subject with DS1. [DS2_STRICT](ECG_STRICT.md) excludes record 202.
  Historical class F weight design was informed by DS2 results. The strict
  subset is internal. Part 1B changes development procedures only. No
  newly calibrated model was tested on either DS2 population in that study.
- **Class F exclusion:** Due to DS1 rarity (`414 / 50,969` beats, ~90% in
  record 208), class F is excluded from `macro_labels`.
- **Single lead & annotated R-peaks:** Beats are segmented around ground-truth
  MIT-BIH R-peak annotations on lead `MLII` only; real-world deployment also
  incurs R-peak detector error and multi-lead variations.

## Ethical / safety note

Misclassifying ventricular (`V`) or supraventricular (`S`) beats as normal (`N`),
or generating excessive false alarms on `N` beats, can cause missed arrhythmias or
clinician alarm fatigue. Neither raw nor calibrated research scores have
clinical validation. Do not use them for medical decisions.

## Reproduce

For the paired comparison run `python scripts/eval_ecg_strict.py --models hist_gb --seed 42`.
The historical commands below use the original protocols and output paths.
Run them in a separate checkout if preserving prior figures or results.
The export command requires an unused bundle path.

```bash
python -m biomed.pipeline configs/ecg_hist_gb_rich_ds1_cv.yaml
python -m biomed.pipeline configs/ecg_hist_gb_rich.yaml
python -m biomed.pipeline configs/ecg_cnn.yaml
python -m biomed.pipeline configs/ecg_rf_dual_rich.yaml
python -m biomed.pipeline configs/ecg_cnn_dual.yaml
python -m biomed.pipeline configs/ecg_cnn_calibrated.yaml
python -m biomed.pipeline configs/ecg_hist_gb_rich_calibrated.yaml
python scripts/select_ecg_weights.py
python scripts/tune_ecg_class_s.py
python scripts/make_ecg_figures.py
python scripts/explain_models.py --tasks ecg
python -m biomed.train configs/ecg_hist_gb_rich_ds1_cv.yaml
```
