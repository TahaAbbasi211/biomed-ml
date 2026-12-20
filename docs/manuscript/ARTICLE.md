# Cross-site evaluation of EEG seizure alarms and ECG beat classification

**Research manuscript | Retrospective pilot | Draft for review**

## Abstract

**Objective.** Assess whether a seizure alarm and an automated beat classifier retain their performance on recordings from other institutions, and determine how the choice of evaluation unit changes the interpretation.

**Design.** We evaluated two gradient boosting models on public recordings. Development used leave-one-patient-out predictions from 10 people with CHB-MIT scalp EEG and 22 with MIT-BIH DS1 ECG. Each model was refitted on its source cohort and applied without target tuning to Siena EEG recordings or INCART Holter excerpts. We measured seizure detection and false notifications per scored hour, and four-class macro-F1 and ventricular recall including beat localization errors.

**Results.** The alarm detected 20 of 21 development seizures but missed all four seizures in four Siena participants over 4.16 hours. It issued four false notifications (0.96 per hour). No decision inside a Siena seizure reached the minimum score of 0.50. Among 32 INCART participants, pooled four-class macro-F1 was 0.546 (nominal 95% patient bootstrap interval 0.425 to 0.625). The mean of individual macro-F1 scores was 0.423 (0.382 to 0.462). Ventricular recall was 62.7% pooled. For supraventricular beats, pooled recall was 68.5%, yet eight of 18 people with this class had no correct detections.

**Interpretation.** The EEG transfer failed on a small, selected sample. The pooled ECG score obscured the failure to classify any supraventricular beats correctly in some individuals. These observations motivate independent evaluation over longer recordings and a wider range of patients before any clinical use.

## Introduction

A seizure detector can score segments correctly while issuing frequent alerts between events. A beat classifier can label annotated peaks accurately while missing beats that an automated detector fails to locate. Event timing rules and the decision to supply reference peaks therefore change the research question [1, 2].

We studied these questions in two separate pipelines. For electroencephalography (EEG), we asked whether alarm onsets coincide with seizures and how often the system alerts outside seizures. For electrocardiography (ECG), we asked how often a beat is both located and assigned the correct class. Each study retains its own population and endpoint.

Patient isolation during model fitting and equal weighting during evaluation address different problems. A person absent from training may still contribute most examples of a rare class in testing. We therefore report both the result for all observations combined and the mean of individual results.

## Participants and recordings

We used four PhysioNet collections, each version 1.0.0 [3-7, 10-13]. The source and target institutions differed. We checked participant keys within cohorts. Cross-database linkage was unavailable. The project protocol describes fixing eligibility, models and endpoints after metadata screening and before inspecting target predictions. The protocol and results first appeared in the same commit, so the timing cannot be independently established. Neither convenience sample had a prospective precision target.

**Table 1. Cohort flow into scoring.** ECG reference counts include unsupported beat symbols used for localization only. EEG counts cover complete four-second frames.

<!-- table:cohorts -->

| Cohort | People | Files | Evaluated observations | Role |
| --- | ---: | ---: | ---: | ---: |
| CHB-MIT | 10 | 30 | 26,346 frames, 21 events | Development |
| Siena | 4 | 4 | 3,744 frames, 4 events | External |
| MIT-BIH DS1 | 22 | 22 | 51,021 beat references | Development |
| INCART | 32 | 32 | 79,329 beat references | External |

<!-- /table -->

### Scalp EEG

We counted 686 EDF files in 24 CHB-MIT case directories. Mapping cases 1 and 21 to one person yielded 23 subject keys. Of 139 seizure-bearing, 534 declared seizure-free and 13 unresolved files, we used 20 previously selected seizure-bearing files from ten people and the first eligible seizure-free file per person in release order. All 42 selected seizure boundaries agreed between summary and marker sources. No clinician readjudicated them for this study.

Of 105,396 file seconds, 12 fell in incomplete frames. The remaining 105,384 seconds included all 7,118 frames with quality flags. Gaps between files contributed no time. In Siena, we screened 41 files in 14 folders and took the smallest file in each folder if below 250,000,000 bytes. Four qualified, all with seizures. Three text records ended 20 seconds before their signal files. We removed those 60 seconds and five incomplete seconds from 15,041 seconds, leaving 14,976 seconds. No event was shifted.

### Ambulatory ECG

We excluded four paced MIT-BIH recordings and restricted development to the conventional DS1 training half of the 44 remaining records [2, 8]. Records 201 and 202 belong to one person. Only 201 was in DS1. Neither internal DS2 population entered this transfer evaluation. The source contained 51,013 references in the four target classes.

We took the first listed 30-minute INCART excerpt per Holter and excluded 43 correlated excerpts from the 75 available. This yielded 16 hours. We excluded three N and two V annotations before time zero. Of the remaining references, five Q and eight lowercase n symbols counted for localization only. Classification retained 79,316 references.

## Signal processing and decisions

### Training and separation

Each development fold excluded one person with all their recordings. We kept filters, windows, rhythm history and alert state separate by recording. Development predictions came from smaller fits than the models transferred to the external cohorts. Earlier development errors informed the design. The external study used one refit per modality, with no target calibration, parameter fitting or threshold search.

Both models used histogram gradient boosting with log loss, learning rate 0.1, at most 15 leaves per tree, minimum leaf size 20, seed 42 and early stopping disabled. EEG used 40 iterations with balanced class weights. ECG used 50 iterations at the source class frequencies.

### EEG from recordings to warnings

We formed 18 bipolar derivations in microvolts. For Siena, we mapped legacy temporal names and calibrated the 512 Hz channels before subtraction. We applied a 63-tap low-pass filter at 100 Hz to the differences before decimation to 256 Hz. The common path applied a forward third-order 0.5-40 Hz Butterworth filter and a 63-tap anti-aliasing filter before decimation to 128 Hz. We retained filter delay on the acquisition clock.

Each nonoverlapping four-second frame yielded 52 spatial and spectral features. At least two seconds of seizure overlap defined a positive training frame. We excluded remaining overlap and ten-second boundary guards from fitting. The source refit used 367 positives and 25,864 negatives. Evaluation retained the 115 guard frames and initial warm-up frames. Quality flags and labels were excluded from the predictors.

A high frame required a score of at least 0.50. Once 75 prior scores were available, the current score also had to exceed their 95th percentile. A warning began at the end of the second consecutive high frame if scored time remained, and cleared at the first low frame end or file cutoff. The earliest possible warning was eight seconds after reset.

### ECG from signals to candidates

INCART lead II served as a proxy for modified lead II. Linear interpolation from 257 to 360 Hz required at most one source sample of buffering. A forward 0.5-40 Hz filter fed a 5-18 Hz detector. We smoothed squared output with fast and slow update coefficients of 0.06 and 0.002. At a confirmed fast peak above both 0.001 and 1.8 times the slow baseline, we searched the last 65 samples for the largest absolute deflection. We required 155 observed samples after reset and at least 83 samples between accepted anchors.

The 48 descriptors included a median of up to eight prior intervals, a 91-sample waveform ending at the anchor and deviations from up to 16 prior candidates. History included candidates regardless of later matching. Of 51,045 DS1 candidates we excluded 683 extras and five matched unsupported labels. We trained on the remaining 50,357 candidates and chose the highest class score without decision weights. Features used samples available by confirmation. Batch scoring after replay does not measure live delivery latency.

## Analysis and primary results

### Outcomes and estimation

We counted the first new warning onset inside each seizure, including the start and excluding the end. Further onsets inside it were duplicates. A warning already active at onset earned no credit. This rule allows no timing collar, so direct comparison with tolerance-based scoring [1] would be misleading. Sensitivity divided detected events by all reference events. False onsets outside events were divided by all scored hours, including seizure time. Delay was defined only for hits.

We rounded references to the 360 Hz grid. In time order, each ECG candidate took the earliest unused reference within ±54 samples (150 ms). The classes were normal and related beats (N), supraventricular ectopic (S), ventricular (V) and fusion (F). A miss adds a false negative and an extra candidate adds a false positive. Per-class F1 equals twice the correct count divided by the sum of reference and prediction counts. We averaged all four class scores, using zero for an undefined F1. Ventricular recall divided correct V labels by all V references.

We pooled counts before computing each metric and separately averaged within-person metrics with equal weights. Undefined recall was omitted only for the affected class. Each target cohort used 20,000 bootstrap samples of whole people with replacement, seed 42. We recomputed pooled and equal-weight statistics using the sampled multiplicities. Intervals use the 2.5th and 97.5th percentiles with linear interpolation. They condition on the predictions and omit refitting variability.

**Table 2. Primary endpoints in the external protocol.** Source estimates give development context. Target means weight eligible people equally. Brackets give nominal 95% intervals. Four-class F1 is macro-F1.

<!-- table:primary -->

| Endpoint | Source pool | Target pool [95%] | Target mean [95%] |
| --- | ---: | ---: | ---: |
| Event sensitivity | 0.9524 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| False alarms/h | 2.7329 | 0.9615 [0.0000, 2.5708] | 0.7335 [0.0000, 2.2005] |
| Four-class F1 | 0.4483 | 0.5459 [0.4253, 0.6245] | 0.4233 [0.3825, 0.4623] |
| V recall | 0.6204 | 0.6271 [0.4487, 0.8224] | 0.6782 [0.5699, 0.7835] |

<!-- /table -->

### External observations

The Siena check restricted to matching end times left one recording with one seizure and no alarms. All four false alarms came from one person. Of the 256 equally likely ordered bootstrap samples of four people, 81 omit that person and yield zero false alarms.

All primary estimates had 20,000 defined draws. All four Siena participants contributed to both EEG metrics. With no detected seizures, resampling yields only zeros. The resulting zero-width interval cannot establish precision. As an illustrative post hoc calculation, four independent events with a common detection probability would give an exact two-sided 95% upper limit of 60.2%. The sampling design does not establish those assumptions.

All 32 INCART participants contributed to macro-F1 and 31 had ventricular references. The higher pooled macro-F1 on INCART cannot establish improvement. Cohort composition, measurement, annotation and training size changed together. We did not perform a cross-site superiority test.

## Where the EEG alarm failed

CHB-MIT replay yielded 20 detections, 11 duplicate notifications and 80 false alarms over 29.27 hours. Median delay among hits was 13.5 seconds. Siena had four misses, no duplicate notifications and four false alarms in one person. Warnings occupied 16 seconds, or 0.107% of scored time. With no hits, detection latency was undefined. All four files contained seizures, so the hourly rate cannot establish alarm burden over a full day.

![EEG score distributions in development and external replay](eeg_scores.png)

**Figure 1. Post hoc analysis of raw EEG scores.** Points show medians and lines span the interquartile range. These summaries weight frames equally. Windows within a seizure are correlated. The dashed line marks the minimum score required before the persistence and history rules.

**Table 3. Decisions reaching the raw gate.** Fractions show qualifying scores over evaluated frames. The expanded interval adds 20 seconds at each end. Nearby background includes full frames up to 120 seconds on either side with no seizure overlap.

<!-- table:diagnostics -->

| Frame rule | CHB-MIT ≥0.50 | Siena ≥0.50 | Siena median | Siena max |
| --- | ---: | ---: | ---: | ---: |
| Decision in event | 249/364 | 0/63 | 0.0451 | 0.4910 |
| Fully inside | 252/349 | 0/61 | 0.0451 | 0.4910 |
| Expanded by 20 s | 289/574 | 0/103 | 0.0377 | 0.4910 |
| Nearby background | 132/1,212 | 1/236 | 0.0317 | 0.5281 |

<!-- /table -->

The primary clock uses decisions ending inside a seizure. A fully contained frame can end exactly at offset and fall outside that clock. Conversely, an early decision can include several seconds of background. The sets need not be nested. Background frames can count more than once near adjacent seizures.

None of the 63 Siena decisions inside seizures reached 0.50, even before applying persistence or the adaptive gate. Extending the diagnostic window yielded the same maximum. Relaxing either downstream rule alone could not have rescued the missed events. The timing check left the primary annotations and scores unchanged.

## Where ECG errors occurred

Of 78,568 candidate beats on INCART, 76,810 matched a reference, leaving 1,758 extras and 2,519 missed references. Localization sensitivity was 96.82% and precision was 97.76%. Of 13 unsupported references, 11 were matched. The remaining 76,799 matches entered the four-class analysis along with all in-scope misses and extras.

**Table 4. INCART end-to-end counts.** Columns denote predicted classes. The extra row counts unmatched candidates. The miss column includes only in-scope references.

<!-- table:matrix -->

| Reference | N | S | V | F | Miss | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N | 64,505 | 832 | 563 | 648 | 2,361 | 68,909 |
| S | 218 | 683 | 87 | 2 | 7 | 997 |
| V | 2,755 | 220 | 5,804 | 336 | 141 | 9,256 |
| F | 70 | 6 | 22 | 48 | 8 | 154 |
| Extra | 594 | 182 | 948 | 34 | 0 | 1,758 |

<!-- /table -->

![INCART recall by class for pooled beats and equally weighted patients](../incart_recall.png)

**Figure 2. Recall including missed beats.** Bars give nominal 95% patient bootstrap intervals. Means include people with references in each class. In N, S, V, F order, pooled precision was 94.7%, 35.5%, 78.2% and 4.5%. F1 was 0.941, 0.468, 0.696 and 0.079. Class analyses beyond V are secondary.

### Post hoc error analysis

One person supplied 591 of 997 S beats. Eight of 18 people with S and six of ten with F had no correct calls for that class. After localization, 307 of 314 S errors and 98 of 106 F errors remained. Matching on native clocks changed four pairs but left both reference rows intact.

Only 48 of 1,068 F calls were correct (4.49%). A further check outside the diagnostic plan excluded extras and unsupported labels. Among the remaining F calls with scores of at least 0.99, 640 of 680 were wrong.

## Discussion

The same evaluation principle exposed different weaknesses. An alarm needs a new onset during a seizure. A beat must be located and assigned the correct label. The Siena scores failed the earliest decision criterion, whereas most INCART errors on S and F references occurred after localization. Scoring only preselected windows would leave alarm timing and missed beats unmeasured.

### What changes when patients count equally?

Pooled S recall describes the fraction of all reference S beats identified. The patient mean describes the average of individual recalls among people with at least one such beat. The difference between 68.5% and 26.8% reflects how strongly the first quantity weights people with frequent ectopy. For V the ordering reversed. The choice of denominator should follow the intended use and be fixed before analysis.

A class with no reference beats contributes zero to a person’s four-class macro-F1, even if the classifier never predicts it. In a secondary analysis, averaging only over classes present in each person’s references raised the patient mean from 0.4233 to 0.6277. All four classes occurred in the pooled data, so pooled macro-F1 stayed at 0.5459. This change in ranking reflects the scoring rule. The predictions were identical.

### Scope of inference

The external pilot was descriptive. Diagnostics followed inspection of the failures and cannot identify causes. Separately, the exploratory development analysis used patient sign flips with Holm adjustment for eight comparisons. Increasing only the V weight cannot reduce V recall, so the corresponding test was withheld and its slot retained with input 1. Of seven reported adjusted p-values, the smallest was 0.09375 for EEG false alarms per hour with adaptive trees versus adaptive logistic regression. Overlapping training sets limit sign exchangeability.

### Distribution shifts and limitations

For each feature we averaged absolute differences between corresponding source and target deciles and divided by the source interquartile range. The mean was 0.715 across 52 EEG features and 0.350 across 47 ECG features after excluding one ECG feature with a source interquartile range at or below 10⁻¹². The calculation compares eligible training rows with all target frames or candidates. Differences in eligibility and class mix complicate interpretation. The two distances use different features and cannot rank the severity of shift between modalities.

The CHB-MIT cohort was enriched for seizure-bearing files. The Siena size limit can favor shorter recordings. Three end-clock discrepancies remain unresolved. Montage, acquisition, age and signal quality could all influence transport. The ECG lead substitution, differences in beat prevalence, brief excerpts and annotation timing further constrain generalization. We lack enough evidence to assess performance across demographic groups. Patient resampling cannot recover patients missing from the sampling frame.

### Implications

An independent follow-up should lock the processing rules before evaluating longer recordings, include seizure-free monitoring and report person-specific support for rare beats. Any redesign informed by these failures will require fresh target data. The observed performance provides no basis for clinical deployment.

## Reproducibility and disclosures

**Study materials.** The [frozen evidence snapshot](https://github.com/TahaAbbasi211/biomed-ml/tree/d7365752b74ea6c9e96d8eef1d2346ec3afd918b/docs) contains the [external protocol](../EXTERNAL_PROTOCOL.md), [results](../external_validation_summary.json) and [diagnostic plan](../EXTERNAL_REVIEW_PROTOCOL.md). These are repository documents. No independent prospective registration is claimed. The [reconstruction guide](README.md) maps each table to public inputs. Local checks repeated the primary bootstrap calculations using stored outcomes. The target runs recorded Python 3.12.10, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 and WFDB 5.16.0.

**Data access.** Obtain source data from the original PhysioNet releases [3-7]. CHB-MIT, MIT-BIH and INCART list Open Data Commons Attribution 1.0. Siena lists Creative Commons Attribution 4.0. The manuscript package contains aggregate evidence. No signals, individual timelines or fitted model files accompany it.

**Author review required.** This draft reports secondary analysis of public recordings. The authors must confirm the applicable ethics review or exemption, consent basis, authorship, contributions, affiliations, funding, competing interests, use of writing tools and any patient or public involvement before submission. No approval or waiver is asserted. Reporting guidance [9] informed the review checklist.

### References

1. Dan J, Pale U, Amirshahi A, et al. [SzCORE: Seizure Community Open-Source Research Evaluation framework for the validation of electroencephalography-based automated seizure detection algorithms](https://doi.org/10.1111/epi.18113). Epilepsia. 2025, 66 Suppl 3, 14–24.
2. de Chazal P, O'Dwyer M, Reilly RB. [Automatic classification of heartbeats using ECG morphology and heartbeat interval features](https://doi.org/10.1109/TBME.2004.827359). IEEE Trans Biomed Eng. 2004, 51(7), 1196–1206.
3. Guttag J. [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/). PhysioNet. 2010. doi 10.13026/C2K01R.
4. Detti P. [Siena Scalp EEG Database](https://physionet.org/content/siena-scalp-eeg/1.0.0/). PhysioNet. 2020. doi 10.13026/5d4a-j060.
5. Moody G, Mark R. [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). PhysioNet. 2005. doi 10.13026/C2F305.
6. Yakushenko E. [St Petersburg INCART 12-lead Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/). PhysioNet. 2008. doi 10.13026/C2V88N.
7. Goldberger AL, Amaral LAN, Glass L, et al. [PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals](https://doi.org/10.1161/01.CIR.101.23.e215). Circulation. 2000, 101(23), e215–220.
8. PhysioNet. [MIT-BIH Arrhythmia Database Directory, Introduction](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm). Subject identity and recording notes.
9. Collins GS, Moons KGM, Dhiman P, et al. [TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods](https://doi.org/10.1136/bmj-2023-078378). BMJ. 2024, 385, e078378.
10. Pollard T, Moody BE, Lehman L, et al. [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z). Nature Health. 2026, 1, 792–795.
11. Shoeb AH. [Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment](https://hdl.handle.net/1721.1/54669). PhD thesis. MIT. 2009.
12. Detti P, Vatti G, Zabalo Manrique de Lara G. [EEG Synchronization Analysis for Seizure Prediction: A Study on Data of Noninvasive Recordings](https://doi.org/10.3390/pr8070846). Processes. 2020, 8(7), 846.
13. Moody GB, Mark RG. [The impact of the MIT-BIH Arrhythmia Database](https://pubmed.ncbi.nlm.nih.gov/11446209/). IEEE Eng Med Biol Mag. 2001, 20(3), 45–50.
