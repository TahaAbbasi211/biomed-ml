# Bonn EEG segment classification

Back to [README](../README.md) · [EEG Model Card](model_card_eeg.md) · [Limitations](LIMITATIONS.md)

## Results: seizure vs. non-seizure EEG

The Bonn dataset has 11,500 EEG segments (178 samples, about 1.03 seconds each) cut
from 500 recordings, in five classes with 2,300 segments each. Class 1 is
seizure activity and classes 2-5 are non-seizure, so the binary task is 20%
positive.

Evaluation: 5-fold `StratifiedGroupKFold` (seed 42), where all segments of
one recording stay on the same side of the split. Precision, recall and F1
are for the seizure class. Values are `mean ± std` over the 5 folds.
The [source reports](eeg_interictal_summary.json) support comparisons across
recordings. Unknown patient identities preclude a patient-disjoint claim.
The historical five-class example below lacks a verified run manifest.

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
macro-F1 (stronger on seizure/eyes-closed/eyes-open, weaker separating the
two interictal sets from raw segments alone).

![Confusion matrix](confusion_matrix.png)
![ROC and precision-recall](roc_pr.png)

### Why the split matters

Every recording is cut into 23 segments. A plain random split puts segments
of the same recording in both train and test, which inflates the score:

| Random forest | F1 | ROC-AUC |
|---|---|---|
| Group-aware split (used for all results) | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Plain random split (leaky) | 0.9580 | 0.9977 |

The [example traces](https://github.com/TahaAbbasi211/biomed-ml/blob/v0.2.1/docs/signals.png)
show two interictal sets from patients with epilepsy. F (set D) was recorded
in the seizure focus and N (set C) in the contralateral hippocampus.
See the [original methods](https://doi.org/10.1103/PhysRevE.64.061907) and
[set mapping](https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi).

Use `python scripts/make_figures.py --signals-only` with local Bonn data to
refresh just this figure. The [v0.2.1 notes](releases/v0.2.1.md) explain the
differences between the original notebook outputs and the grouped replay.

## Interictal and ictal segments in the intracranial subsets

On the full 5-set benchmark (`S vs {F, N, O, Z}`), half of the negative
samples (`O`, `Z`) are surface scalp EEGs from healthy volunteers. Out-of-fold
inspection (`Random forest`, 21 features) confirms that healthy surface recordings
yield few false positive segments (`Z = 0.00%` `[0/2,300]`, `O = 0.26%`
`[6/2,300]`), while **96.3%** (`158 / 164`) of all false positives come from
intracranial interictal sets (`F = 5.13%` `[118/2,300]`, `N = 1.74%` `[40/2,300]`).

Using `BonnEEGDataset(sets=...)` and `scripts/eval_eeg_interictal.py`, we isolate
two intracranial benchmarks under the same 5-fold
`StratifiedGroupKFold` (`seed = 42`) recording-disjoint protocol:

1. **Interictal vs. Ictal (`S vs {F, N}`):** 300 intracranial recordings
   (`6,900` segments, `33.3%` positive), separating ictal activity (`S`) from
   contralateral hippocampal (`N`) and seizure-focus (`F`) interictal
   activity.
2. **Focal Interictal vs. Ictal (`S vs F`):** 200 recordings (`4,600` segments,
   `50.0%` positive), separating seizure (`S`) from interictal segments recorded
   inside the epileptogenic zone itself (`F`).

Comparing feature sets, adding the 7 scale- and DC-offset-invariant
`EEGComplexityFeatures` (`hjorth_mobility`, `hjorth_complexity`,
`spectral_entropy`, `sef95`, `petrosian_fd`, `subwin_std_cv`, `crest_factor`)
creates a 28-feature tabular pipeline (`stats` + `band_power` + `eeg_complexity`)
that narrows the gap with the 1D CNN on `S vs {F, N}` and surpasses it on the
smaller `S vs F` cohort.

### Interictal vs. Ictal (`S vs {F, N}`, `n = 6,900`, 300 recordings, 33.3% positive)

| Model & Features | Config / Source | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| 1D CNN (waveform, fold-norm) | `configs/eeg_interictal_cnn.yaml` | 0.9735 ± 0.0095 | 0.9536 ± 0.0269 | 0.9683 ± 0.0139 | 0.9606 ± 0.0137 | 0.9957 ± 0.0030 |
| Random forest (28 +complexity) | `configs/eeg_interictal_rf_complexity.yaml` | 0.9709 ± 0.0102 | 0.9519 ± 0.0378 | 0.9630 ± 0.0205 | 0.9568 ± 0.0141 | 0.9967 ± 0.0021 |
| HistGB balanced (28 +complexity) | `eval_eeg_interictal.py` | 0.9703 ± 0.0082 | 0.9582 ± 0.0275 | 0.9535 ± 0.0267 | 0.9554 ± 0.0120 | 0.9967 ± 0.0019 |
| Random forest (21 base) | `configs/eeg_interictal_rf.yaml` | 0.9619 ± 0.0098 | 0.9388 ± 0.0332 | 0.9491 ± 0.0296 | 0.9433 ± 0.0141 | 0.9943 ± 0.0030 |
| HistGB balanced (21 base) | `eval_eeg_interictal.py` | 0.9607 ± 0.0100 | 0.9444 ± 0.0322 | 0.9387 ± 0.0165 | 0.9411 ± 0.0137 | 0.9942 ± 0.0026 |
| Logistic regression (21 base) | `configs/eeg_interictal_logreg.yaml` | 0.9541 ± 0.0109 | 0.9308 ± 0.0270 | 0.9326 ± 0.0366 | 0.9311 ± 0.0168 | 0.9899 ± 0.0051 |

### Focal Interictal vs. Ictal (`S vs F`, `n = 4,600`, 200 recordings, 50.0% positive)

| Model & Features | Config / Source | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Random forest (28 +complexity) | `configs/eeg_focal_rf_complexity.yaml` | 0.9683 ± 0.0178 | 0.9682 ± 0.0237 | 0.9687 ± 0.0198 | 0.9683 ± 0.0178 | 0.9955 ± 0.0050 |
| HistGB balanced (28 +complexity) | `eval_eeg_interictal.py` | 0.9674 ± 0.0166 | 0.9718 ± 0.0219 | 0.9630 ± 0.0196 | 0.9673 ± 0.0167 | 0.9956 ± 0.0051 |
| Random forest (21 base) | `configs/eeg_focal_rf.yaml` | 0.9620 ± 0.0164 | 0.9593 ± 0.0230 | 0.9652 ± 0.0196 | 0.9621 ± 0.0164 | 0.9941 ± 0.0057 |
| HistGB balanced (21 base) | `eval_eeg_interictal.py` | 0.9585 ± 0.0144 | 0.9579 ± 0.0229 | 0.9596 ± 0.0182 | 0.9586 ± 0.0143 | 0.9942 ± 0.0050 |
| 1D CNN (waveform, fold-norm) | `configs/eeg_focal_cnn.yaml` | 0.9585 ± 0.0252 | 0.9644 ± 0.0260 | 0.9522 ± 0.0288 | 0.9582 ± 0.0256 | 0.9930 ± 0.0066 |
| Logistic regression (21 base) | `eval_eeg_interictal.py` | 0.9463 ± 0.0073 | 0.9588 ± 0.0232 | 0.9335 ± 0.0159 | 0.9457 ± 0.0068 | 0.9892 ± 0.0075 |

> [!NOTE]
> Both intracranial runs have lower accuracy than the five-set run for
> CNN (0.9794 → 0.9735 → 0.9585) and RF 21 (0.9748 → 0.9619 → 0.9620).
> Positive prevalence increases from 20% to 50%. At fixed sensitivity
> and false-positive rate this would increase precision. The actual runs
> also change the negative populations, training set and error rates.
> The F1 changes cannot be attributed to prevalence alone.

### Per-set error analysis & held-out explainability (`Random forest`)

Out-of-fold `P(pred = seizure)` at threshold `0.5` shows where complexity
features help most:

| Evaluation & Model | `S` (sensitivity) | `F` (focal FPR) | `N` (hipp. FPR) | `O` (eyes closed) | `Z` (eyes open) |
|---|---:|---:|---:|---:|---:|
| All 5 sets, RF (21 base) | 94.43% (2,172/2,300) | 5.13% (118/2,300) | 1.74% (40/2,300) | 0.26% (6/2,300) | 0.00% (0/2,300) |
| `S vs {F, N}`, RF (21 base) | 95.00% (2,185/2,300) | 4.43% (102/2,300) | 1.91% (44/2,300) | — | — |
| `S vs {F, N}`, RF (28 +complexity) | 96.35% (2,216/2,300) | 3.78% (87/2,300) | 1.26% (29/2,300) | — | — |
| `S vs F`, RF (21 base) | 96.57% (2,221/2,300) | 4.13% (95/2,300) | — | — | — |
| `S vs F`, RF (28 +complexity) | 96.96% (2,230/2,300) | 3.26% (75/2,300) | — | — | — |

On held-out 5-fold `S vs {F, N}` validation folds (`n_repeats = 5`),
`line_length` still dominates the 21-feature model (`0.2668 ± 0.0559` F1 drop,
followed by `rms` `0.0105 ± 0.0124`). With the 28-feature extractor,
**`hjorth_complexity` becomes #1** (`0.0660 ± 0.0367` F1 drop), ahead of
`line_length` (`0.0071 ± 0.0108`), `rms` (`0.0059 ± 0.0117`), and `petrosian_fd`
(`0.0049 ± 0.0029`) — shifting reliance from raw signal excursion toward
scale-invariant rhythmicity and waveform complexity
([eeg_interictal_summary.json](eeg_interictal_summary.json)).

![Interictal vs. ictal EEG analysis](eeg_interictal_comparison.png)
