# Model Card: CHB-MIT Continuous Scalp EEG Seizure Detection (`chbmit`)

Back to [README](../README.md) · [Detailed CHB-MIT Results](CHBMIT.md) · [Limitations](LIMITATIONS.md)

## Intended use

Research and educational benchmarking of **patient-wise** multi-channel scalp
EEG seizure detection in `biomed-ml`, testing true cross-patient generalization
under strict `StratifiedGroupKFold` and Leave-One-Patient-Out (`LeaveOneGroupOut`)
evaluation without patient leakage.

## NOT intended use

- **Not clinically validated and not a medical device.**
- Do not use for epilepsy diagnosis, real-time ICU/EMU seizure alarms,
  clinical triage, patient monitoring, or treatment decisions.
- At a `9.09%` window positive rate without patient-specific adaptation,
  sensitivity drops below `27%` on some unseen patients (`chb18`, `chb20`,
  `chb08`) while false-positive rate reaches `33.66%` on others (`chb02`).

## Data

- **Source:** PhysioNet CHB-MIT Scalp EEG Database v1.0.0
  (`https://physionet.org/files/chbmit/1.0.0`), continuous pediatric intractable
  epilepsy scalp EEG recordings originally sampled at `256 Hz`.
- **Cohort & deduplication (`src/biomed/datasets/chbmit.py`):** 10 distinct
  subjects (`chb01`, `chb02`, `chb03`, `chb05`, `chb08`, `chb11`, `chb18`,
  `chb19`, `chb20`, `chb22`), 2 seizure-bearing `.edf` files + 1 `*-summary.txt`
  per subject (`30` files total, `909.28 MB`). `chb21` is explicitly excluded
  because `SUBJECT-INFO` identifies `chb21` as the same subject as `chb01`
  recorded 1.5 years later.
- **Montage & size:** Standardized 18-channel bipolar longitudinal/transverse
  montage (`FP1-F7`, `F7-T7`, `T7-P7`, `P7-O1`, `FP1-F3`, `F3-C3`, `C3-P3`,
  `P3-O1`, `FP2-F4`, `F4-C4`, `C4-P4`, `P4-O2`, `FP2-F8`, `F8-T8`, `T8-P8`,
  `P8-O2`, `FZ-CZ`, `CZ-PZ`) loaded via pure-NumPy 16-bit EDF reader (`read_edf`)
  into **4,037** 4-second windows (**367** ictal positives, **3,670** background
  negatives; exact `9.09%` positive rate per patient; range `154–1,001` windows
  per patient).
- **Citations:**
  - Shoeb A (2009). Application of Machine Learning to Epileptic Seizure Onset
    Detection and Treatment. PhD Thesis, Massachusetts Institute of Technology.
  - Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG,
    Mietus JE, Moody GB, Peng C-K, Stanley HE (2000). PhysioBank, PhysioToolkit,
    and PhysioNet: Components of a New Research Resource for Complex Physiologic
    Signals. *Circulation* 101(23):e215–e220.

## Preprocessing & features

- **Signal conditioning:** Zero-phase 3rd-order Butterworth bandpass
  (`0.5–40.0 Hz`, `sosfiltfilt`) followed by integer-ratio downsampling from
  `256 Hz` to `128.0 Hz` and segmentation into non-overlapping `4.0 s`
  (`512`-sample) windows.
- **Boundary guard & background sampling:** Windows overlapping an annotated
  seizure by `>= 2.0 s` are labeled positive (`1`); windows inside a `±10.0 s`
  seizure-boundary guard zone are discarded; non-seizure background windows are
  evenly subsampled (`np.linspace`) up to `max_neg_per_pos = 10` per file.
- **Tabular models (`MultiChannelEEGFeatures`, `eeg_multichannel`, 52 causal
  features):** Extracts 12 single-channel metrics strictly within each 4 s window
  (`log_rms`, `log_line_length`, `hjorth_mobility`, `hjorth_complexity`,
  `spectral_entropy`, `sef95`, relative Welch PSD `delta`/`theta`/`alpha`/`beta`/`gamma`
  over `0.5–40 Hz`, `crest_factor`), aggregates each across the 18 channels via
  `{mean, std, q90, max}` (`48` features), and appends `4` spatial features
  (`spatial_rms_ratio`, `spatial_ll_ratio`, `mean_abs_corr`, `q90_abs_corr`). No
  patient-level or recording-level lookahead normalization is used.
- **1D CNN (`cnn1d`):** `SignalWaveformFeatures(normalize="fold")` standardizes
  each of the 18 channels strictly using training-fold statistics and passes
  `(N, 18, 512)` tensors (`9,216` flattened values) into `TorchCNN1DClassifier`.

## Models

- **Logistic Regression (`configs/chbmit_logreg.yaml`):** `StandardScaler` +
  `LogisticRegression(max_iter=1000, class_weight="balanced")` on 52 causal
  features.
- **Random Forest (`configs/chbmit_rf.yaml`):**
  `RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)`
  on 52 causal features.
- **HistGB balanced (`configs/chbmit_hist_gb.yaml`):**
  `HistGradientBoostingClassifier(class_weight="balanced", random_state=42)` on
  52 causal features.
- **1D CNN (`configs/chbmit_cnn.yaml`):** `TorchCNN1DClassifier(epochs=15,
  batch_size=128, lr=0.0015, stem_stride=2, patience=4)` with fold-wise
  normalization and patient-group early stopping on `(18, 512)` waveforms.

## Evaluation protocol

- **Primary CV:** 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, seed=42)`
  grouped by patient ID (`groups = chb01..chb22`, zero patient overlap).
- **Cluster uncertainty:** `2,000`-replicate patient-clustered bootstrap (`seed=42`)
  on pooled out-of-fold predictions (`bootstrap_metric_ci(..., groups=groups)`).
- **Patient generalization:** 10-fold Leave-One-Patient-Out (`LeaveOneGroupOut`).
- **Leakage control:** Comparison against ungrouped 5-fold `StratifiedKFold(seed=42)`.

## Results

### Patient-wise 5-fold CV & OOF 95% clustered CIs (`chbmit_summary.json`)

| Model | Config | Accuracy | Precision | Recall | F1 | ROC-AUC (CV) | OOF ROC-AUC [95% CI] | OOF PR-AUC |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Logistic regression (52) | `configs/chbmit_logreg.yaml` | 0.7854 ± 0.1615 | 0.3277 ± 0.2190 | 0.6902 ± 0.2680 | 0.4116 ± 0.2065 | 0.8090 ± 0.1771 | 0.7738 `[0.6628, 0.9093]` | 0.4531 |
| Random forest (52) | `configs/chbmit_rf.yaml` | 0.9008 ± 0.0731 | 0.6806 ± 0.3228 | 0.5688 ± 0.2597 | 0.5324 ± 0.1608 | 0.8685 ± 0.0950 | 0.8565 `[0.7970, 0.9322]` | 0.5545 |
| HistGB balanced (52) | `configs/chbmit_hist_gb.yaml` | 0.8965 ± 0.0719 | 0.5849 ± 0.2815 | 0.5687 ± 0.2753 | 0.5147 ± 0.1837 | 0.8472 ± 0.1185 | 0.8303 `[0.7583, 0.9226]` | 0.4942 |
| 1D CNN (18ch fold-norm) | `configs/chbmit_cnn.yaml` | 0.6746 ± 0.2562 | 0.3738 ± 0.3553 | 0.7744 ± 0.2699 | 0.3800 ± 0.1817 | 0.8833 ± 0.0837 | 0.8037 `[0.7453, 0.8870]` | 0.4330 |

### Leave-One-Patient-Out & leakage comparison (`chbmit_summary.json`)

- **LOPO (`10` unseen patients):** Random Forest achieves `0.9161 ± 0.0966` ROC-AUC
  and `0.5368 ± 0.2788` F1 (`FPR = 0.0530 ± 0.1119`), spanning from `chb22`
  (`F1 = 0.9254`) and `chb11` (`F1 = 0.9231`) down to `chb18` (`F1 = 0.0909`) and
  `chb02` (`F1 = 0.3578`, `FPR = 0.3366`). HistGB achieves `0.8918 ± 0.1140`
  ROC-AUC and `0.5208 ± 0.2284` F1.
- **Leakage check:** Ungrouped random splitting inflates Random Forest F1 by
  `+0.3163` (`0.5324 -> 0.8487`) and HistGB F1 by `+0.3426` (`0.5147 -> 0.8573`).

## Explainability

![CHB-MIT patient-wise analysis](chbmit_analysis.png)

Held-out 5-fold patient-wise permutation importance (`Random forest`, `scoring="roc_auc"`,
`n_repeats=5`, `seed=42`; [chbmit_summary.json](chbmit_summary.json)) shows that
ictal spike-density and amplitude statistics aggregated across the 18 channels
drive generalization: `log_line_length_mean` ranks first (`0.0467 ± 0.0149`
ROC-AUC drop), ahead of `log_rms_mean` (`0.0175 ± 0.0117`) and
`log_line_length_q90` (`0.0118 ± 0.0082`), followed by spatial spectral variance
(`beta_rel_std` `0.0035 ± 0.0099`, `hjorth_complexity_std` `0.0031 ± 0.0074`, and
`spatial_rms_ratio` `0.0020 ± 0.0035`).

## Known limitations

- **Subsampled cohort:** Evaluates 10 distinct patients, 2 seizure-bearing EDF
  recordings each, and `10:1` subsampled background negatives (~1 seizure-to-10
  background ratio), rather than all 23 patients and 24-hour continuous
  interictal monitoring where false-alarm rate per hour is far stricter.
- **Inter-patient calibration & threshold instability:** Cross-patient 95% CIs on
  `n = 10` subjects span `>0.29` F1 width for classical models (`[0.3809, 0.6783]`
  for RF), and the uncalibrated 1D CNN drops from `0.8833` fold-mean ROC-AUC to
  `0.8037` pooled OOF ROC-AUC (`0.2916` OOF F1).
- **Fixed bipolar montage assumption:** Requires all 18 `COMMON_18_CHANNELS`
  bipolar pairs to be present (with `read_edf` resolving duplicate or `-0`
  suffixed labels such as `T8-P8`).

## Ethical / safety note

Pediatric seizure monitoring carries severe clinical consequences for missed
seizures (status epilepticus, SUDEP risk) and alarm fatigue (`>33%` false-positive
rate observed in LOPO on `chb02`). None of these models is calibrated, thresholded
for false alarms per hour, or cleared for clinical deployment.

## Reproduce

```bash
python scripts/download_chbmit.py --workers 2
python scripts/eval_chbmit.py
python -m biomed.pipeline configs/chbmit_logreg.yaml
python -m biomed.pipeline configs/chbmit_rf.yaml
python -m biomed.pipeline configs/chbmit_hist_gb.yaml
python -m biomed.pipeline configs/chbmit_cnn.yaml
```
