# Model card · ECG beat classification and detection

[Research results](RESULTS.md) · [Historical comparisons](ECG.md) · [Strict split](ECG_STRICT.md) · [External evaluation](EXTERNAL_VALIDATION.md)

**Decision units** · An annotated beat in the offline benchmark and a candidate found by a causal detector in the replay study. Use these models to study classification, calibration and detection errors. Weak supraventricular and fusion performance rules out relying on their scores for clinical screening or triage.

## Reference vocabulary and identity

The [MIT-BIH mapping](../src/biomed/datasets/mitbih.py) excludes paced recordings 102, 104, 107 and 217. Of the 44 remaining records, [201 and 202 share a subject](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm). The conventional de Chazal split has 43 unique people overall. DS1 includes 201. DS2 includes 202. DS2_STRICT omits those 2,134 test beats, leaving 21 unseen people.

<!-- results:splits -->

| Partition | People within split | Beats | N | S | V | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DS1 | 22 | 50,969 | 45,824 | 943 | 3,788 | 414 |
| DS2 | 22 | 49,661 | 44,218 | 1,836 | 3,219 | 388 |
| DS2_STRICT | 21 | 47,527 | 42,159 | 1,781 | 3,200 | 387 |

<!-- /results -->

The [split audit](ecg_strict_summary.json) counts usable annotated beats. N groups normal, bundle branch block and specified escape beats. S denotes supraventricular ectopic beats, V ventricular beats and F fusion of ventricular and normal beats. Q is outside the classifier vocabulary. The [identity protocol](ECG_STRICT.md) groups fits and validation by person, computes context separately per record and aligns beats by record plus original annotation position.

## Offline classification

The loader resolves MLII in mV at 360 Hz, optionally adding the other lead. A third-order 0.5–40 Hz forward-backward filter uses the whole recording. Each window contains 90 preceding samples and 110 starting at the annotated peak. Both adjacent R–R intervals are required. First and last mapped annotations and incomplete windows are excluded. Rich features use local rhythm and record templates. The 57-feature baseline, 90-feature extension and hybrid waveform CNN are [separate models](ECG.md).

- **History.** The original automatic-stopping HistGB achieved strict NSV macro-F1 0.6987. Earlier DS2 observation informed the zero F weight policy. Historical Stage B reused globally fitted out-of-fold predictions across later calibration splits. Both holdouts have development exposure. Changes under removal of record 202 cannot quantify the causal effect of leakage.
- **Training.** [Nested calibration](ECG_CALIBRATION.md) uses five outer and three inner patient folds on DS1. Each inner fit excludes its validation subjects and the outer test subjects. The calibration map learned from inner predictions applies to the refitted outer model. Joint training also fits decision weights. Setting the F weight to zero suppresses F predictions. Weights affect the final decision only. Raw and calibrated probabilities retain explicit class identities.
- **Model selection.** The fixed 25-iteration calibration study and a separate search selecting 75 both used DS1 with automatic stopping disabled. On the [strict test](RESULTS.md#internal-holdout), raw argmax gave pooled four-class macro-F1 of 0.6769 and 0.6572 respectively. Only six test subjects contributed F examples. All six adjusted paired intervals include zero. The [holdout](ECG_HOLDOUT.md) leaves the ranking uncertain.

## End-to-end replay

The lower-gate [development model](GENERALIZATION_REVIEW.md) uses a forward detector with energy multiplier 1.8, 48 history-based features and 50 HistGB iterations. The descriptor is defined at candidate confirmation, which can occur after the estimated beat location. It uses only samples and history available then. The [external evaluator](../src/biomed/evaluation/external.py) scores candidates in a batch after replay. It measures classification performance without annotated peaks as inputs. Live delivery latency remains unmeasured.

For [INCART](EXTERNAL_PROTOCOL.md) the frozen DS1 refit uses unweighted argmax. Standard lead II substitutes for MLII. Linear interpolation from 257 to 360 Hz requires up to one source sample of buffering. Chronological one-to-one matching allows ±54 samples at 360 Hz. Misses reduce recall and extras reduce precision. [External results](RESULTS.md#ecg-with-beat-detection) include unsupported labels only in detection counts. S recall and F precision remain problematic, including [high-confidence errors](EXTERNAL_REVIEW.md).

## Limits and use

One excerpt per Holter reduces within-patient duplication. It leaves device, population and recording-duration shifts unresolved. There is no prospective or demographic subgroup validation. The [explorer](STREAMLIT.md) checks the bytes of `models/ecg_hist_gb_rich_ds1_cv.joblib`. The bundle lacks a verified training manifest. Offline demo scores are uncalibrated. They cannot substitute for either the strict benchmark or detector evaluation.

**Methods reference** · de Chazal P, O'Dwyer M and Reilly RB (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. See [dataset citations](RESULTS.md#data-and-citation).
