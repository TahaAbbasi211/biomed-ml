# Research results

[Overview](../README.md) · [EEG events](#eeg-event-detection) · [ECG pipeline](#ecg-with-beat-detection) · [Offline ECG](#ecg-at-annotated-peaks) · [Evidence index](results_index.json)

**Check the sampling unit and decision time before comparing scores.** An annotated peak removes the need to locate the beat. A continuous EEG evaluation counts false notifications between seizures. Neither cost appears in an offline classification score on selected windows.

| Task | Held-out unit | When is a decision possible? | Detailed evidence |
|---|---|---|---|
| Bonn EEG | Recording | After 178 single-channel samples | [Segment results](model_card_eeg.md) · [Subsets](eeg_interictal_summary.json) |
| Sampled CHB-MIT | Patient | After offline filtering of the record | [Window results](model_card_chbmit.md) · [Scores](chbmit_summary.json) |
| EEG alarm | Patient or external cohort | Offline record or consecutive complete frames in replay | [Events](#eeg-event-detection) |
| MIT-BIH classifier | Patient in strict protocol | Annotated peak, both adjacent intervals and full record | [Holdout](#ecg-at-annotated-peaks) |
| ECG detector and classifier | Patient or external cohort | Features at confirmation plus buffering, batch scoring after replay | [Detection and classification](#ecg-with-beat-detection) |
| Cleveland | Row | After clinical fields are collected | [Discrimination](model_card_heart.md) · [Nested results](nested_bootstrap_summary.json) |

## EEG event detection

![Paired panels showing event counts and false alarms per scored hour for six CHB-MIT policies and one external Siena pilot](eeg_event_burden.png)

The first six rows use the same 30 selected CHB-MIT recordings from ten people, with one person held out at a time. LR denotes balanced logistic regression. Fixed gates use 0.50. Inner search uses patient-held-out training scores. Delay is the median among hits only. Offline timings describe the annotation clock and include future signal information.

<!-- results:events -->

| Policy | Hours | Hits / events | False | False/h | Warning time | Median delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Offline LR · fixed | 29.27 | 15/21 | 563 | 19.233 | 10.51% | 10 s |
| Offline LR · inner search | 29.27 | 10/21 | 68 | 2.323 | 1.05% | 23.5 s |
| Causal LR · fixed | 29.27 | 14/21 | 545 | 18.618 | 10.49% | 11 s |
| Causal LR · inner search | 29.27 | 11/21 | 53 | 1.811 | 1.24% | 22 s |
| Causal tree · fixed | 29.27 | 18/21 | 212 | 7.242 | 6.90% | 12 s |
| Causal tree · adaptive | 29.27 | 20/21 | 80 | 2.733 | 1.48% | 13.5 s |
| Siena · adaptive tree | 4.16 | 0/4 | 4 | 0.962 | 0.11% | Undefined |

<!-- /results -->

A warning starts at the end of the second consecutive high frame, provided scored time remains. It clears at the end of the first low frame or the recording cutoff. The first warning onset inside each seizure interval (start inclusive, end exclusive) counts as a hit. Further onsets inside it are duplicates. A warning that began before the seizure earns no detection credit.

The false alarm rate divides onsets outside seizures by all scored hours, including seizure time. Warning time is the fraction of scored seconds with an active warning. Gaps and incomplete tails contribute no exposure. Causal replay measures timing on the signal clock. It excludes block delivery, model computation and notification transport.

- **Alarm budget.** In all ten [offline](CHBMIT_EVENTS.md) and nine of ten [causal](CAUSAL_SIGNALS.md) LR searches, no threshold met the training target of at most one false alarm per hour averaged across patients. These folds used the fallback rule. The selected recordings cannot establish an all-day false alarm rate.
- **Development.** The adaptive gate also requires exceeding the 95th percentile of the previous 75 scores once available. The [tree review](GENERALIZATION_REVIEW.md) reports a nominal patient-bootstrap interval of 0.87–5.54 false alarms/h. Both additional hits relative to the fixed tree came from one patient.
- **Transfer.** Four people each contributed one seizure-bearing file to [Siena](EXTERNAL_VALIDATION.md). All false notifications came from one person. With zero hits, every bootstrap sensitivity draw is zero. This degeneracy conveys little about future sensitivity. [Score inspection](EXTERNAL_REVIEW.md) found that none of the in-event decision boundaries reached the raw gate. Acquisition, age and signal differences remain hypotheses.

Sources · [Offline](chbmit_events_summary.json) · [Causal LR](causal_replay_summary.json) · [Fixed tree](generalization_summary.json) · [Adaptive tree](generalization_review_summary.json) · [External](external_validation_summary.json)

## ECG with beat detection

[Development](GENERALIZATION_REVIEW.md) held out each MIT-BIH DS1 subject. [Transfer](EXTERNAL_PROTOCOL.md) refitted the lower-gate classifier on DS1 and froze it for INCART. The sites have distinct acquisitions and no shared identity key. There was no target calibration or threshold search.

<!-- results:external_ecg -->

INCART four-class macro-F1 was **0.5459 [0.4253, 0.6245]** pooled and **0.4233 [0.3825, 0.4623]** with equal patient weights (nominal 95% intervals).

<!-- /results -->

![Pooled and equal-patient recall for each INCART class with patient bootstrap intervals](incart_recall.png)

<!-- results:incart -->

| Class | Beats | People | Precision | F1 | Pooled recall [95%] | Patient recall [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N | 68,909 | 32 | 0.9466 | 0.9413 | 0.9361 [0.8931, 0.9674] | 0.9324 [0.8778, 0.9689] |
| S | 997 | 18 | 0.3552 | 0.4678 | 0.6851 [0.3258, 0.7579] | 0.2679 [0.1438, 0.4018] |
| V | 9,256 | 31 | 0.7818 | 0.6959 | 0.6271 [0.4487, 0.8224] | 0.6782 [0.5699, 0.7835] |
| F | 154 | 10 | 0.0449 | 0.0786 | 0.3117 [0.0333, 0.5272] | 0.2156 [0.0149, 0.4559] |

<!-- /results -->

The [class definitions](model_card_ecg.md) are shared with the offline task. Precision and F1 pool all in-scope decisions. Person counts refer to people with at least one reference of that class. Patient recall averages their within-person recalls. All 32 people enter the four-class patient macro-F1 with a fixed vocabulary and zero for undefined class F1.

The [external matrix](external_validation_summary.json) includes a miss column and an extra-candidate row. It covers 79,316 in-scope references. Detection includes 13 additional unsupported references. The [error review](EXTERNAL_REVIEW.md) shows why even high-scoring fusion calls need scrutiny. Class F precision rounds to 4.5%. There is no validated abstention policy.

## ECG at annotated peaks

NSV and NSVF denote macro-F1 averaged over three and four named classes respectively. Both use the complete prediction population. The historical three-class average omits the F term. The strict comparison retains F in its primary endpoint.

### Training study

[Grouped DS1 calibration](ECG_CALIBRATION.md) generated fresh inner predictions within each outer training population. The reported values pool the untouched outer predictions. HistGB used 25 iterations. Brier is the mean sum of squared probability errors across classes. ECE weights absolute confidence versus accuracy gaps by frequency in ten equal-width bins. Decision weights leave these probability metrics unchanged.

<!-- results:calibration -->

| DS1 · HistGB 25 | NSV | NSVF | Brier | ECE |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0.7443 | 0.5938 | 0.0908 | 0.0091 |
| Temperature | 0.7443 | 0.5938 | 0.0912 | 0.0083 |
| Sigmoid | 0.6600 | 0.4950 | 0.0808 | 0.0098 |
| Sigmoid + weights (F = 1) | 0.7179 | 0.5384 | 0.0808 | 0.0098 |
| Sigmoid + weights (F = 0) | 0.7179 | 0.5384 | 0.0808 | 0.0098 |

<!-- /results -->

[DS1 aggregate](ecg_calibration_nested_summary.json) · [Paired analysis](ECG_DS1_PAIRED.md) · [Reliability diagrams](ecg_nested_reliability.png)

### Internal holdout

The separate DS1-only iteration search selected 75 by mean grouped fold NSV. This is a selection result. The subsequent [locked test](ECG_HOLDOUT_PROTOCOL.md) used raw argmax for the comparison below. Each row pools the same 47,527 annotated beats of 21 unseen subjects.

<!-- results:strict -->

| DS2_STRICT · raw | Accuracy | NSV | NSVF | S F1 | F F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HistGB 25 | 0.9322 | 0.6989 | 0.6769 | 0.1828 | 0.6109 |
| HistGB 75 | 0.9424 | 0.7069 | 0.6572 | 0.1809 | 0.5084 |
| Logistic | 0.8634 | 0.6581 | 0.5251 | 0.1219 | 0.1263 |
| Forest | 0.9366 | 0.6983 | 0.6442 | 0.1846 | 0.4820 |

<!-- /results -->

The NSVF difference for 75 minus 25 was −0.0196 with an adjusted interval of [−0.0468, 0.0486]. Each of six predeclared contrasts used a paired 10,000-draw subject bootstrap at 99.17% per contrast. All six intervals cross zero. The [holdout report](ECG_HOLDOUT.md) also gives the calibrated rules and overlapping conventional population. Historical automatic stopping belongs to [Part 1A](ECG_STRICT.md).

[Holdout aggregate](ecg_holdout_summary.json) · [Paired intervals](ecg_holdout_intervals.png) · [Split audit](ecg_strict_summary.json)

## Interpreting uncertainty

- A fold mean weights folds equally. A pooled out-of-fold score computes a metric once over all held-out rows. A patient mean weights eligible people equally. Fold SD describes variation across splits.
- Bootstrap intervals condition on fixed predictions. Grouped draws preserve observed within-person correlation, but omit refitting and model-selection variability. External intervals use 20,000 patient draws. Few patients, rare classes and event enrichment can make nominal coverage misleading.
- The [patient study](PATIENT_STATISTICS.md) evaluated seven exploratory endpoints in an eight-slot family. The smallest adjusted sign-flip p was 0.09375. The [statistical review](STATISTICAL_REVIEW.md) explains the reserved slot, exchangeability assumption and sensitivity checks. Older bootstrap tail fractions in the [archive](nested_bootstrap_summary.json) do not establish significance.
- [Permutation analyses](explain_summary.json) measure held-out performance loss under feature shuffling. Correlated features can substitute for each other. The conventional ECG explanation includes the shared subject. These analyses cannot determine physiological causes.

## Rebuild and audit

```bash
python scripts/build_research_docs.py --check
python scripts/build_research_docs.py
python -m pytest -q tests/test_research_docs.py
```

The first command checks the marked blocks, input and builder digests, and existing image bytes without rendering. The second regenerates the marked blocks, two PNGs and [index](results_index.json) from local aggregate reports. Both commands reject any change to the pinned source inventory before writing. Neither needs patient files, fitted bundles or network access. Rendering may vary with fonts and Matplotlib versions.

The [Part 9 snapshot](https://github.com/TahaAbbasi211/biomed-ml/tree/1a86c884ea6fa25c82c89fd559160857a0d36c65/docs) fixes the source reports for this edition. The index records SHA-256 after newline normalization, available source identifiers and the JSON subtrees used by each generated block. For example, look up `transport` for the README comparison and `external_ecg` for the INCART aggregate sentence. Some studies predate run manifests or report a dirty checkout. A report digest identifies the published evidence only. Exact training run IDs remain unavailable for those studies.

The [previous README](https://github.com/TahaAbbasi211/biomed-ml/blob/1a86c884ea6fa25c82c89fd559160857a0d36c65/README.md) preserves the longer historical tables and figures. Read those alongside the [Bonn label correction](EEG.md), [conventional DS2 history](ECG.md), [prediction integrity checks](ECG_INTEGRITY.md) and [resampling caveats](LIMITATIONS.md). A prior figure caption or saved probability array cannot establish patient independence on its own.

[Public audit](audit/RESEARCH_AUDIT.md) · [Acquisition and QC](CHBMIT_QUALITY.md) · [Artifact review](CHBMIT_ARTIFACTS.md) · [New run manifests](REPRODUCIBILITY.md) · [Interface contract](STREAMLIT.md)

## Data and citation

Consult the original access rules and cite the source datasets. The research summaries contain aggregate results. Keep raw recordings, local annotations and prediction timelines outside publication artifacts.

- [Bonn EEG](https://doi.org/10.1103/PhysRevE.64.061907) · Andrzejak RG et al. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity. *Physical Review E* 64, 061907. The loader accepts MAT or text files in `data/eeg/raw/{Z,O,N,F,S}/`.
- [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/) · Shoeb A (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*. MIT doctoral thesis. See the [EDF inventory](CHBMIT_INVENTORY.md) for cohort selection under `data/chbmit/`.
- [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) · Moody GB and Mark RG (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine* 20(3), 45–50. The loader expects WFDB headers, signals and annotations in `data/ecg/mitdb/`.
- [Siena](https://physionet.org/content/siena-scalp-eeg/1.0.0/) and [INCART](https://physionet.org/content/incartdb/1.0.0/) · See the [locked protocol](EXTERNAL_PROTOCOL.md) for excerpts, channels and exclusions. For PhysioNet, see Goldberger AL et al. (2000), *Circulation* 101, e215–e220.
- [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) · Detrano R et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology* 64(5), 304–310. The repository includes a binary [Cleveland CSV](https://github.com/TahaAbbasi211/biomed-ml/blob/v0.2.1/data/heart/heart.csv).
