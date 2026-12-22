# Research documentation

Start with the [results and uncertainty](RESULTS.md), [limitations](LIMITATIONS.md) and [draft manuscript](manuscript/ARTICLE.md). The studies are retrospective. The external EEG pilot missed all four events.

## Find a study

| Study | Methods and checks | Model card |
|---|---|---|
| Bonn EEG | [Recording splits and interictal sets](EEG.md) · [Exploration notebooks](https://github.com/TahaAbbasi211/biomed-ml/tree/v0.2.1/notebooks) | [Bonn](model_card_eeg.md) |
| CHB-MIT EEG | [Inventory](CHBMIT_INVENTORY.md) · [Quality](CHBMIT_QUALITY.md) · [Artifacts](CHBMIT_ARTIFACTS.md) · [Window benchmark](CHBMIT.md) · [Events](CHBMIT_EVENTS.md) · [Error review](CHBMIT_EVENT_REVIEW.md) | [CHB-MIT](model_card_chbmit.md) |
| MIT-BIH ECG | [Beat features](ECG.md) · [Identity](ECG_STRICT.md) · [Calibration](ECG_CALIBRATION.md) · [DS1](ECG_DS1_PAIRED.md) · [Holdout](ECG_HOLDOUT.md) · [Integrity](ECG_INTEGRITY.md) | [MIT-BIH](model_card_ecg.md) |
| Cleveland | [Secondary tabular benchmark and replay](REPRODUCIBILITY.md) | [Cleveland](model_card_heart.md) |

## Compare patients and sites

- [Signal timing](CAUSAL_SIGNALS.md) and [causality checks](CAUSAL_REVIEW.md)
- [Generalization protocol](GENERALIZATION_PROTOCOL.md), [results](GENERALIZATION.md) and [review](GENERALIZATION_REVIEW.md)
- [Statistical plan](STATISTICAL_PROTOCOL.md), [patient-level inference](PATIENT_STATISTICS.md) and [review](STATISTICAL_REVIEW.md)
- [External protocol](EXTERNAL_PROTOCOL.md), [Siena and INCART](EXTERNAL_VALIDATION.md) and [failure analysis](EXTERNAL_REVIEW.md)

## Run and verify

- [Streamlit explorer](STREAMLIT.md) · [Rebuild the manuscript](manuscript/README.md) · [Reproducibility](REPRODUCIBILITY.md)
- [Initial audit](audit/RESEARCH_AUDIT.md) · [Research history](history/IMPLEMENTATION_PROGRESS.md) · [Original validation](RELEASE_VALIDATION.md)
- [Distribution terms](DISTRIBUTION.md) · [v0.2.0](releases/v0.2.0.md) · [v0.2.1](releases/v0.2.1.md)
