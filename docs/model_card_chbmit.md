# Model card · Scalp EEG across CHB-MIT and Siena

[Research results](RESULTS.md#eeg-event-detection) · [Window benchmark](CHBMIT.md) · [Signal contract](CAUSAL_SIGNALS.md) · [External evaluation](EXTERNAL_VALIDATION.md)

**Decision units** · A sampled four-second window and a notification onset answer separate questions. These studies support retrospective research into seizure recognition, timing and alarm burden. The Siena pilot missed every seizure. Do not rely on these models for patient monitoring.

## Population and reference labels

Ten CHB-MIT patients contribute two seizure-bearing files each. The [event cohort](CHBMIT_INVENTORY.md) adds one declared seizure-free file per person. The repeated case chb21 maps to chb01 and contributes no separate subject. The [quality review](CHBMIT_QUALITY.md) checked markers against summary boundaries. Declared absence depends on source annotations. There was no independent clinical readjudication.

### Sampled windows · offline only

The [loader](../src/biomed/datasets/chbmit.py) selects 18 bipolar channels at 256 Hz, applies a zero-phase 0.5–40 Hz filter and resamples to 128 Hz. Each 18 × 512 frame receives label 1 for at least two seconds of seizure overlap. The sampler then removes remaining overlap and ten-second boundary guards and spreads up to ten negatives per positive across each recording.

The 20 seizure-bearing files yielded 367 positives and 3,670 negatives. The [forest](../configs/chbmit_rf.yaml) uses 48 summaries of channel descriptors and four spatial features. Those features use samples inside a window **after** whole-record filtering. The [CNN](../configs/chbmit_cnn.yaml) uses standardized multichannel waveforms. Neither offline input is available prospectively at the nominal frame end.

[Forest results](chbmit_summary.json) use five stratified patient-grouped folds, seed 42. Nominal 95% intervals resample people 2,000 times from fixed out-of-fold predictions.

<!-- results:sampled -->

| Endpoint | Fold mean ± SD | Pooled [95%] |
| --- | ---: | ---: |
| Ictal F1 | 0.5324 ± 0.1608 | 0.4994 [0.3809, 0.6783] |
| ROC-AUC | 0.8685 ± 0.0950 | 0.8565 [0.7970, 0.9322] |

<!-- /results -->

Leave-one-patient-out forest F1 ranges from 0.0909 on chb18 to 0.9254 on chb22. Enriched prevalence and missing background time preclude an hourly false alarm estimate here.

### Event detection · complete recording grids

[Offline](CHBMIT_EVENTS.md) and [forward-filtered](CAUSAL_SIGNALS.md) logistic models each use their own scaler and class-balanced fit. Training excludes guards. Evaluation includes all 26,346 frames, including 115 guards and 7,118 flagged windows, with possible overlap. Flags stay outside the features. [Artifacts](CHBMIT_ARTIFACTS.md) can affect signals even after these checks.

The causal path filters forward and decimates through a 63-tap FIR with 31 samples of delay at 256 Hz. The clock stays at observed frame end. State resets at recording boundaries. The second consecutive high frame can first trigger at eight seconds. Only an onset inside the seizure counts. Device and transport delays remain unmeasured.

The [adaptive tree](GENERALIZATION_REVIEW.md) uses 40 balanced HistGB iterations with early stopping disabled. It adds a past-only quantile gate after 75 scores. In development it detected 20 of 21 events, with 80 false notifications in 29.27 scored hours. Median delay of 13.5 seconds applies to detections. Earlier pilot errors informed development.

## External failure and limits

The [locked transfer](EXTERNAL_PROTOCOL.md) refitted the tree on CHB-MIT and reconstructed 18 derivations from 512 Hz Siena EEG with forward resampling. The size rule retained four files from four of 14 folders. All contained seizures. In 4.16 hours there were four false notifications and zero of four events detected. Latency is undefined. [Error analysis](EXTERNAL_REVIEW.md) found a maximum in-event decision score below the 0.50 gate.

The cohorts cannot quantify all-day monitoring performance, demographic parity or the separate effects of montage, age and signal quality. Scores have no calibrated risk interpretation. The [app](STREAMLIT.md) demonstrates synthetic timing. Its offline EEG bundle belongs to [Bonn](model_card_eeg.md).
