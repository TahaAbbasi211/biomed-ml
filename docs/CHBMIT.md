# CHB-MIT sampled EEG window classification (patient-wise split)

Back to [README](../README.md) · [CHB-MIT Model Card](model_card_chbmit.md) · [Bonn EEG Results](EEG.md) · [Limitations](LIMITATIONS.md)

## Cohort & window extraction

The historical results below use sampled windows from seizure-bearing files.
See the [Part 2 inventory](CHBMIT_INVENTORY.md) for coverage, annotation
conflicts and the checks required before expanding this cohort.
The [offline event pilot](CHBMIT_EVENTS.md) uses complete recording grids
and its own patient-wise evaluation. The sampled results below cannot
estimate false alarms per monitored hour.

To evaluate true **cross-patient** scalp EEG generalization (in contrast to the
recording-grouped Bonn intracranial/surface benchmark), we evaluate on a
10-patient subset of the PhysioNet **CHB-MIT Scalp EEG Database** (`1.0.0`):
`chb01`, `chb02`, `chb03`, `chb05`, `chb08`, `chb11`, `chb18`, `chb19`, `chb20`,
and `chb22` (`chb21` is explicitly excluded because PhysioNet `SUBJECT-INFO`
records it as the same subject as `chb01` recorded 1.5 years later).

- **Recordings:** Two seizure-bearing `.edf` files plus one `*-summary.txt` per
  patient (`30` files total, `909.28 MB`), downloaded deterministically via
  `scripts/download_chbmit.py` and read with a zero-dependency pure-NumPy 16-bit
  EDF reader (`src/biomed/datasets/chbmit.py`).
- **Channels & filtering:** Standard 18-channel bipolar TCP montage
  (`FP1-F7` through `CZ-PZ`), zero-phase 3rd-order Butterworth bandpass at
  `0.5–40.0 Hz` (`sosfiltfilt`), and downsampling from `256 Hz` to `128.0 Hz`.
- **Windows & seizure-boundary guard:** Non-overlapping `4.0 s` (`512`-sample)
  windows (`n = 4,037`, `367` ictal / `3,670` non-seizure, `9.09%` positive
  rate). Windows overlapping a seizure interval by at least `2.0 s` are labeled
  ictal (`1`) first. Other windows overlapping a seizure or its 10-second
  guard on either side are excluded,
  and remaining background windows are evenly subsampled (`np.linspace`) up to
  a `10:1` negative-to-positive ratio per recording.

## Patient-wise 5-fold CV & clustered 95% confidence intervals

Evaluation uses 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
grouped by **patient ID** (1, 2, 3, 2 and 2 held-out patients respectively
in the local seed-42 reconstruction), plus `2,000`
patient-clustered bootstrap replicates (`seed=42`) on pooled out-of-fold (OOF)
predictions (`scripts/eval_chbmit.py`, [chbmit_summary.json](chbmit_summary.json)):

| Model | Config | Accuracy | F1 | ROC-AUC (CV) | OOF ROC-AUC [95% patient CI] | OOF PR-AUC |
|---|---|---:|---:|---:|---|---:|
| Logistic regression (52 feat) | `configs/chbmit_logreg.yaml` | 0.7854 ± 0.1615 | 0.4116 ± 0.2065 | 0.8090 ± 0.1771 | 0.7738 `[0.6628, 0.9093]` | 0.4531 |
| Random forest (52 feat) | `configs/chbmit_rf.yaml` | 0.9008 ± 0.0731 | 0.5324 ± 0.1608 | 0.8685 ± 0.0950 | 0.8565 `[0.7970, 0.9322]` | 0.5545 |
| HistGB balanced (52 feat) | `configs/chbmit_hist_gb.yaml` | 0.8965 ± 0.0719 | 0.5147 ± 0.1837 | 0.8472 ± 0.1185 | 0.8303 `[0.7583, 0.9226]` | 0.4942 |
| 1D CNN (18ch waveform) | `configs/chbmit_cnn.yaml` | 0.6746 ± 0.2562 | 0.3800 ± 0.1817 | 0.8833 ± 0.0837 | 0.8037 `[0.7453, 0.8870]` | 0.4330 |

Additional 5-fold patient-wise CV precision and recall (`mean ± std`):
- **Logistic regression (`52` feat):** precision `0.3277 ± 0.2190`, recall `0.6902 ± 0.2680` (OOF F1 `0.3571 [0.2849, 0.5260]`).
- **Random forest (`52` feat):** precision `0.6806 ± 0.3228`, recall `0.5688 ± 0.2597` (OOF F1 `0.4994 [0.3809, 0.6783]`).
- **HistGB balanced (`52` feat):** precision `0.5849 ± 0.2815`, recall `0.5687 ± 0.2753` (OOF F1 `0.4863 [0.3630, 0.6646]`).
- **1D CNN (`18ch` fold-norm):** precision `0.3738 ± 0.3553`, recall `0.7744 ± 0.2699` (OOF F1 `0.2916 [0.2305, 0.5263]`).

> [!NOTE]
> The 1D CNN achieves the highest within-fold ROC-AUC (`0.8833 ± 0.0837`) and
> recall (`0.7744 ± 0.2699`), but its pooled OOF ROC-AUC (`0.8037`) and F1
> (`0.2916`) drop sharply relative to fold-wise discrimination. Uncalibrated
> raw waveform CNN probabilities shift scale across unseen patient folds, whereas
> tree ensembles (`Random forest` OOF ROC-AUC `0.8565`, OOF PR-AUC `0.5545`)
> aggregate more consistently across patients using spatial-spectral
> summaries. Zero-phase filtering uses future samples in the recording.

![CHB-MIT patient-wise analysis](chbmit_analysis.png)

## Why patient-wise splitting matters (leakage check)

Ignoring patient identity with a naive `StratifiedKFold` random split puts
adjacent 4-second windows from the **same patient** in both training and
validation folds. This makes patient-specific background morphology available
in both partitions and can inflate scores.

| Model (52 offline features) | Protocol | F1 (`mean ± std`) | ROC-AUC (`mean ± std`) |
|---|---|---:|---:|
| Random forest | Patient-wise 5-fold (`StratifiedGroupKFold`) | 0.5324 ± 0.1608 | 0.8685 ± 0.0950 |
| Random forest | Naive random 5-fold (leaky) | 0.8487 ± 0.0119 | 0.9765 ± 0.0141 |
| HistGB balanced | Patient-wise 5-fold (`StratifiedGroupKFold`) | 0.5147 ± 0.1837 | 0.8472 ± 0.1185 |
| HistGB balanced | Naive random 5-fold (leaky) | 0.8573 ± 0.0330 | 0.9736 ± 0.0167 |

Random window splitting creates an artificial **`+0.3163` F1** (`+0.1080`
ROC-AUC) illusion for Random Forest and **`+0.3426` F1** (`+0.1264` ROC-AUC)
illusion for HistGB, masking true cross-patient difficulty.

## Leave-One-Patient-Out (LOPO) generalization

Training on 9 patients and testing on the single held-out patient
(`LeaveOneGroupOut`, 10 folds) exposes huge inter-subject variability across
the cohort:

- **Random forest LOPO (`10` patients):** accuracy `0.9122 ± 0.0882`, precision
  `0.8052 ± 0.2817`, recall `0.5642 ± 0.3587`, F1 `0.5368 ± 0.2788`, FPR
  `0.0530 ± 0.1119`, ROC-AUC `0.9161 ± 0.0966`.
- **HistGB balanced LOPO (`10` patients):** accuracy `0.9064 ± 0.0833`,
  precision `0.7179 ± 0.2817`, recall `0.5624 ± 0.3385`, F1 `0.5208 ± 0.2284`,
  FPR `0.0592 ± 0.1081`, ROC-AUC `0.8918 ± 0.1140`.

Per-patient Random Forest LOPO breakdown (`chbmit_summary.json`):

| Held-out patient | Windows (Pos / Neg) | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `chb01` | 187 (17 / 170) | 0.9572 | 1.0000 | 0.5294 | 0.6923 | 0.0000 | 0.9950 |
| `chb02` | 451 (41 / 410) | 0.6896 | 0.2203 | 0.9512 | 0.3578 | 0.3366 | 0.9615 |
| `chb03` | 330 (30 / 300) | 0.9303 | 0.8182 | 0.3000 | 0.4390 | 0.0067 | 0.8814 |
| `chb05` | 627 (57 / 570) | 0.8469 | 0.3691 | 0.9649 | 0.5340 | 0.1649 | 0.9710 |
| `chb08` | 1,001 (91 / 910) | 0.9271 | 0.8000 | 0.2637 | 0.3967 | 0.0066 | 0.7344 |
| `chb11` | 154 (14 / 140) | 0.9870 | 1.0000 | 0.8571 | 0.9231 | 0.0000 | 0.9995 |
| `chb18` | 231 (21 / 210) | 0.9134 | 1.0000 | 0.0476 | 0.0909 | 0.0000 | 0.7862 |
| `chb19` | 418 (38 / 380) | 0.9617 | 0.9583 | 0.6053 | 0.7419 | 0.0026 | 0.9792 |
| `chb20` | 286 (26 / 260) | 0.9231 | 1.0000 | 0.1538 | 0.2667 | 0.0000 | 0.8540 |
| `chb22` | 352 (32 / 320) | 0.9858 | 0.8857 | 0.9688 | 0.9254 | 0.0125 | 0.9984 |

While `chb11`, `chb22`, `chb19`, and `chb01` transfer cleanly (`F1 = 0.69–0.93`,
`ROC-AUC >= 0.979`), a single global threshold under-triggers sharply on
`chb18` (`Recall = 0.0476`), `chb20` (`Recall = 0.1538`), and `chb08`
(`Recall = 0.2637`, `ROC-AUC = 0.7344`), while over-alarming on `chb02`
(`FPR = 33.66%` despite `ROC-AUC = 0.9615`).

## Held-out patient-wise explainability

Running permutation importance (`scoring="roc_auc"`, `n_repeats=5`, `seed=42`)
strictly across the 5 held-out validation folds of `Random forest` shows which
offline spatial-spectral features carry signal across unseen patients (panel D of
[chbmit_analysis.png](chbmit_analysis.png)):

| Rank | Feature | ROC-AUC drop (`mean ± std`) | Interpretation |
|---:|---|---:|---|
| 1 | `log_line_length_mean` | `0.0467 ± 0.0149` | Cross-channel average curve length / spike density |
| 2 | `log_rms_mean` | `0.0175 ± 0.0117` | Mean multi-channel signal amplitude |
| 3 | `log_line_length_q90` | `0.0118 ± 0.0082` | High-quantile (focal/regional) ictal spike activity |
| 4 | `log_line_length_max` | `0.0039 ± 0.0143` | Peak-channel line length |
| 5 | `beta_rel_std` | `0.0035 ± 0.0099` | Cross-channel spatial variance in beta power (`13–30 Hz`) |
| 6 | `hjorth_complexity_std` | `0.0031 ± 0.0074` | Spatial variance in waveform complexity |
| 7 | `theta_rel_max` | `0.0025 ± 0.0041` | Peak-channel relative theta power (`4–8 Hz`) |
| 8 | `spatial_rms_ratio` | `0.0020 ± 0.0035` | Focal-to-median amplitude asymmetry (`max / median RMS`) |

## Reproduce

```bash
python scripts/download_chbmit.py --workers 2
python scripts/eval_chbmit.py
python -m biomed.pipeline configs/chbmit_logreg.yaml
python -m biomed.pipeline configs/chbmit_rf.yaml
python -m biomed.pipeline configs/chbmit_hist_gb.yaml
python -m biomed.pipeline configs/chbmit_cnn.yaml
```
