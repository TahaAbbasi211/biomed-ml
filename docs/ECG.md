# MIT-BIH ECG arrhythmia classification

Back to [README](../README.md) · [ECG Model Card](model_card_ecg.md) · [Limitations](LIMITATIONS.md)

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

![Example ECG beats](ecg_beats.png)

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
> and 2-channel Hybrid 1D CNN) are standalone benchmark implementations and are
> separate from the BioVanta website model (**HistGradientBoosting**, 84 features,
> v3.1.0), which lives in the [BioVanta website](https://biovanta.ir/en/).
