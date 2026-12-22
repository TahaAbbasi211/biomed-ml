# MIT-BIH ECG arrhythmia classification

Back to [README](../README.md) · [ECG Model Card](model_card_ecg.md) · [Limitations](LIMITATIONS.md)

The [causal pilot](CAUSAL_SIGNALS.md) evaluates MLII beat localization on
DS1 separately. The classification results below use reference annotations
and future context. See the [research results](RESULTS.md) for the later
strict holdout and separate end-to-end INCART transfer.

## Results: ECG arrhythmia classification (MIT-BIH)

Single-lead ECG beats from the MIT-BIH Arrhythmia Database (360 Hz, 44
non-paced records; paced records 102, 104, 107, 217 excluded per AAMI) are
bandpass filtered (0.5–40 Hz, 3rd-order Butterworth), segmented around annotated
R peaks (90 samples before, 110 starting at the peak, plus pre/post R-R intervals), assigned
AAMI labels N, S, V, F (Q/unclassifiable dropped), and evaluated with either:
- 57 baseline features (`ECGBeatFeatures`),
- 90 extended physiological features (`ECGBeatRichFeatures`: 57 base + 10 local
  rhythm/prematurity features + 23 record-median template & P/QRS/ST-T regional
  morphology features), or
- a 2-channel Hybrid 1D CNN + 15 rhythm-context features (`SignalWaveformFeatures`
  with beat waveform and per-record median residual channel + `ECGRhythmFeatures`,
  `configs/ecg_cnn.yaml`).

The historical de Chazal et al. (2004) partition is record-disjoint. DS1
has 22 subjects. Conventional DS2 has 22 subjects, including one shared
with DS1 via records 201 and 202. [Strict evaluation](ECG_STRICT.md)
keeps DS1 and tests 21 unseen subjects after excluding 202. The historical
DS2 figures and holdout tables below use all 22 test records. Historical
figures may describe the entire test set as unseen. Only 21 people were new.
[Part 1B](ECG_CALIBRATION.md) reports a separate grouped DS1 calibration
study and documents patient-safe stopping and iteration selection.

[Example ECG beats in the full checkout](https://github.com/TahaAbbasi211/biomed-ml/blob/v0.2.1/docs/ecg_beats.png)

| Split | Patients | Total beats | N (0) | S (1) | V (2) | F (3) |
|---|---:|---:|---:|---:|---:|---:|
| DS1 (train / CV) | 22 | 50,969 | 45,824 | 943 | 3,788 | 414 |
| DS2 (test holdout) | 22 | 49,661 | 44,218 | 1,836 | 3,219 | 388 |
| DS2_STRICT (internal test) | 21 | 47,527 | 42,159 | 1,781 | 3,200 | 387 |

**Why class F is excluded from `macro_labels`:** Fusion beats (F) make up under
1% of DS1 (`414 / 50,969`, 0.81%), and ~90% of DS1 F beats (`372 / 414`) come
from a single patient (record 208). This limits evidence about new patients.
We keep the historical N/S/V average for comparison. Part 1B reports
all four classes and the four-class average as well.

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
(`docs/ecg_weights_ds1.json`). **Correction to the archived JSON** — Its
`f_weight_rationale` incorrectly dates the zero-weight policy to before DS2
exposure. New runs write to unique directories under `outputs/part1b/`.
While the weight-selection script uses DS1 only,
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

### Conventional DS1 → DS2 evaluation (one shared subject)

| Model & Features | Config | Accuracy | Macro-F1 (N, S, V) | F1 N (44,218) | F1 S (1,836) | F1 V (3,219) |
|---|---|---:|---:|---:|---:|---:|
| `ecg_rf` plain (57 base) | `configs/ecg_rf_plain.yaml` | 0.8816 | 0.6702 | 0.9341 | 0.1701 | 0.9065 |
| `ecg_rf` weighted (57 base) | `configs/ecg_rf.yaml` | 0.9275 | 0.6818 | 0.9622 | 0.1701 | 0.9130 |
| `logreg` (90 rich) | `configs/ecg_logreg_rich.yaml` | 0.8553 | 0.6570 | 0.9186 | 0.1238 | 0.9286 |
| `ecg_rf` (90 rich) | `configs/ecg_rf_rich.yaml` | 0.9372 | 0.7019 | 0.9665 | 0.1970 | 0.9423 |
| `hist_gb` balanced (90 rich) | `configs/ecg_hist_gb_rich.yaml` | 0.9370 | 0.7031 | 0.9666 | 0.1879 | 0.9549 |
| Hybrid 1D CNN (2ch + 15 RR) | `configs/ecg_cnn.yaml` | 0.9105 | 0.7306 | 0.9514 | 0.3179 | 0.9225 |

![ECG model comparison](ecg_model_comparison.png)
![ECG confusion matrices](ecg_confusion_matrix.png)

On the 57-feature baseline, the weighted rule improves `[N, S, V]` macro-F1 by
only `0.0116` (`0.6818` vs. `0.6702`), mostly because `F = 0` moves false F
predictions back to N (`2,487` of `2,623` beats predicted as F move to N,
including `2,356` true N beats). Adding the 90 physiological features lifts `ecg_rf`
and `hist_gb` above `0.70` macro-F1 and `0.94+` V-class F1, while the Hybrid
1D CNN (`2ch + 15 RR`) reaches the highest DS2 `[N, S, V]` macro-F1 (`0.7306`)
and nearly doubles DS2 Class S F1 (`0.3179`, recall `0.4172`, precision `0.2568`).

> [!NOTE]
> The ECG benchmarks in this repository (57-feature RF, 90-feature RF/LogReg/HistGB,
> 171-feature dual-lead RF, and Hybrid 1D CNN variants) are standalone benchmark
> implementations and are separate from the BioVanta website model
> (**HistGradientBoosting**, 84 features, v3.1.0), which lives in the
> [BioVanta website](https://biovanta.ir/en/).

### Stage B: Improving Class S (second lead, calibration, threshold tuning)

Every non-paced MIT-BIH record provides `'MLII'` plus a second precordial lead
(`'V1'` in 38/44 records; `'V2'`, `'V4'`, or `'V5'` in the remaining 6 records).
The historical study included dual-lead extraction with 171 features,
calibration and DS1 decision-weight tuning. **Correction to the archived
`ecg_stage_b_ds1.json` and figure** — Re-splitting one global OOF matrix
let outer subjects influence the base fits used to train calibration and
decision rules. Rows called “Nested” below retain the original terminology
and values for traceability. Treat them as dependent development scores.
Bracketed vectors summarize the full-DS1 search. The individual folds
used varying rules recorded in the archive under `nested_cv` and
`fold_weights`. The [corrected study](ECG_CALIBRATION.md) fits sigmoid
maps on log probabilities and normalizes across classes.
This problem concerns DS1 selection. The conventional DS2 rows are separate
historical holdout results with the shared subject and design exposure noted
above. The current `scripts/tune_ecg_class_s.py` rebuilds all inner fits.

![Stage B calibration and PR curves](ecg_stage_b_calibration_pr.png)

#### Historical DS1 5-fold OOF tuning and calibration with known dependency

| Model | Setting | Accuracy | Macro-F1 (N, S, V) | F1 S | Precision S | Recall S | ECE | ECE S | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid 1D CNN (`2ch + 15 RR`) | Raw OOF argmax | 0.9074 | 0.7444 | 0.3923 | 0.2571 | 0.8271 | 0.0843 | 0.0904 | 0.1592 |
| Hybrid 1D CNN (`2ch + 15 RR`) | Nested sigmoid + `[1, 4, 1.5, 0]` | 0.9505 | 0.7682 | 0.4450 | 0.3499 | 0.6108 | 0.0039 | 0.0122 | 0.0768 |
| Dual Hybrid CNN (`4ch + 15 RR`) | Raw OOF argmax | 0.9063 | 0.7372 | 0.3904 | 0.2619 | 0.7667 | 0.0476 | 0.0733 | 0.1586 |
| Dual Hybrid CNN (`4ch + 15 RR`) | Nested raw + `[1, 0.4, 0.5, 0]` | 0.9423 | 0.7620 | 0.4457 | 0.3240 | 0.7137 | — | — | — |
| `hist_gb` balanced (`90 rich`) | Raw OOF argmax | 0.9475 | 0.7454 | 0.3796 | 0.2998 | 0.5175 | 0.0238 | 0.0197 | 0.0864 |
| `hist_gb` balanced (`90 rich`) | Nested sigmoid + `[1, 6, 1.5, 0]` | 0.9460 | 0.7537 | 0.3861 | 0.2807 | 0.6182 | 0.0094 | 0.0144 | 0.0812 |
| `ecg_rf` (`171 dual rich`) | Raw OOF argmax | 0.9410 | 0.6996 | 0.2804 | 0.2494 | 0.3203 | 0.0711 | 0.0467 | 0.0960 |

#### Stage B DS1 → conventional DS2 holdout

| Model & Stage B Addition | Config | Accuracy | Macro-F1 (N, S, V) | F1 N | F1 S | Precision S | Recall S | F1 V | DS2 ECE / ECE S |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ecg_rf` dual-lead (`171 dual rich`) | `configs/ecg_rf_dual_rich.yaml` | 0.9450 | 0.7089 | 0.9708 | 0.2023 | 0.2905 | 0.1552 | 0.9536 | 0.0550 / 0.0249 |
| `hist_gb` balanced calibrated (`90 rich`) | `configs/ecg_hist_gb_rich_calibrated.yaml` | 0.9269 | 0.7033 | 0.9606 | 0.1907 | 0.1824 | 0.1999 | 0.9584 | 0.0273 / 0.0312 |
| Dual Hybrid 1D CNN (`4ch + 15 RR`, tuned) | `configs/ecg_cnn_dual.yaml` | 0.9256 | 0.7214 | 0.9597 | 0.2941 | 0.2684 | 0.3252 | 0.9105 | 0.0182 / 0.0536 |
| Hybrid 1D CNN calibrated (`2ch + 15 RR`, ensemble) | `configs/ecg_cnn_calibrated.yaml` | 0.9337 | 0.7442 | 0.9640 | 0.3280 | 0.3092 | 0.3491 | 0.9405 | 0.0194 / 0.0189 |

Findings on conventional DS2 follow.
- **Calibration + DS1-tuned weights on Hybrid 1D CNN (`configs/ecg_cnn_calibrated.yaml`)**
  achieves the highest DS2 accuracy among neural runs (`0.9337` vs. `0.9105`),
  highest DS2 `[N, S, V]` macro-F1 (`0.7442` vs. `0.7306`), highest DS2 Class S
  F1 (`0.3280`, precision `0.3092` vs. `0.2568`), and cuts DS2 NLL (`0.3460 -> 0.1699`),
  Brier (`0.1555 -> 0.0839`), and `ECE_S` (`0.0487 -> 0.0189`).
- **Dual-lead tabular features (`configs/ecg_rf_dual_rich.yaml`)** lift `ecg_rf`
  over the 90-feature single-lead baseline on DS2 across all metrics
  (`0.9450` vs. `0.9372` accuracy, `0.7089` vs. `0.7019` macro-F1, `0.2023` vs.
  `0.1970` Class S F1, `0.9536` vs. `0.9423` Class V F1), whereas the 4-channel
  Dual Hybrid CNN (`0.7214` macro-F1, `0.2941` Class S F1) trails its
  single-lead counterpart. Second-lead heterogeneity is a possible explanation.
- **HistGB calibration (`configs/ecg_hist_gb_rich_calibrated.yaml`)** improves
  DS2 calibration (`ECE 0.0406 -> 0.0273`, `ECE_S 0.0467 -> 0.0312`, Brier
  `0.1105 -> 0.0907`) and Class V F1 (`0.9584`), with a small Class S gain
  (`0.1907` vs. `0.1879`).
