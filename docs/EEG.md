# Bonn EEG seizure detection

Back to [README](../README.md) · [EEG Model Card](model_card_eeg.md) · [Limitations](LIMITATIONS.md)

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

![Confusion matrix](confusion_matrix.png)
![ROC and precision-recall](roc_pr.png)

### Why the split matters

Every recording is cut into 23 segments. A plain random split puts segments
of the same recording in both train and test, which inflates the score:

| Random forest | F1 | ROC-AUC |
|---|---|---|
| Group-aware split (used for all results) | 0.9376 ± 0.0475 | 0.9951 ± 0.0060 |
| Plain random split (leaky) | 0.9580 | 0.9977 |

![Example signals](signals.png)
