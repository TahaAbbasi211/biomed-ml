# Model card · Bonn EEG segment classification

[Research results](RESULTS.md) · [Full comparisons](EEG.md) · [Aggregate data](eeg_interictal_summary.json) · [Source and citation](RESULTS.md#data-and-citation)

**Decision unit** · One complete single-channel EEG segment. Use this benchmark to study feature choices and the effect of the negative class. It cannot measure seizure onset, false alarms per hour or performance on an unseen patient.

## Population and labels

The [loader](../src/biomed/datasets/eeg_bonn.py) reads 100 files per set. Each 4,097-sample recording yields 23 disjoint windows of 178 samples with three trailing samples unused. At the configured 173.61 Hz, a window spans about 1.03 seconds. The rate is a dataset assumption. Each window inherits its file label.

| Set | Code | Recording condition | Binary target |
|---|---:|---|---:|
| S | 1 | Intracranial, ictal | 1 |
| F | 2 | Interictal, within focus | 0 |
| N | 3 | Interictal, contralateral hippocampal region | 0 |
| O | 4 | Surface, eyes closed | 0 |
| Z | 5 | Surface, eyes open | 0 |

All sets together give 2,300 ictal and 9,200 other segments. Five-way prediction uses the set labels and has a [separate evaluation](EEG.md). The binary models here score membership in S.

## Models and evaluation

The [baseline forest](../configs/eeg_rf.yaml) uses ten time-domain statistics and eleven Welch spectral features (128-sample subwindows). The [extended forest](../configs/eeg_interictal_rf_complexity.yaml) adds seven complexity measures. The [CNN](../configs/eeg_cnn.yaml) uses standardized waveform samples. Decisions require the end of the segment. Historical preprocessing before the supplied recordings is outside this timing guarantee.

Ictal F1 below is mean ± sample SD across five stratified recording-grouped folds, seed 42. Every row includes S. RF column numbers count input features.

<!-- results:bonn -->

| Negatives | Files | RF · 21 | RF · 28 | 1D CNN |
| --- | ---: | ---: | ---: | ---: |
| F, N, O, Z | 500 | 0.9376 ± 0.0475 | 0.9458 ± 0.0414 | 0.9507 ± 0.0411 |
| F, N | 300 | 0.9433 ± 0.0141 | 0.9568 ± 0.0141 | 0.9606 ± 0.0137 |
| F | 200 | 0.9621 ± 0.0164 | 0.9683 ± 0.0178 | 0.9582 ± 0.0256 |

<!-- /results -->

The [recording bootstrap](nested_bootstrap_summary.json) gives pooled F1 0.9566 [0.9337, 0.9747] for RF 28 on S versus F and N (nominal 95%, 2,000 draws). The interval conditions on stored predictions. The [permutation study](EEG.md) shows that the importance of line length changes when complexity features enter the model.

## Limits and use

- Files lack patient identifiers. Separate recordings can come from the same person. Resampling recordings cannot recover between-person uncertainty.
- Surface and intracranial acquisition differ. Restricting negatives changes prevalence, comparison difficulty and training data simultaneously. Differences between rows cannot isolate a causal feature effect. See the [gamma ablation](LIMITATIONS.md).
- There is no demographic subgroup validation, prospective monitoring study or external validation of this model. The Siena experiment uses a [different multichannel detector](model_card_chbmit.md).
- The [explorer](STREAMLIT.md) checks the bytes of `models/eeg_random_forest.joblib`. The historical bundle lacks a verified membership manifest. Its scores are uncalibrated educational outputs. Use the grouped evaluations above for research and avoid diagnostic or treatment use.
