# Part 7 · External pilot protocol v1

Freeze after screening public metadata, before fitting or inspecting any target
predictions. Parent `2abfc9010c345bb3db08e50a55397914042d4a16`. These are
transport experiments on separate acquisitions. Different recruiting sites,
cohorts, identifiers and devices support independence. De-identified sources
lack cross-site linkage, so personal identity across databases cannot be proven.

## Cohorts and exclusions

- EEG source is the verified Part 5 causal CHB-MIT snapshot of 30 files from
  ten participants. Target is [Siena 1.0.0](https://physionet.org/content/siena-scalp-eeg/1.0.0/).
  Screen all 14 folders. Take the smallest EDF by byte count per folder if
  under 250,000,000 bytes. This fixes PN00-4, PN05-4, PN06-5 and PN12-3.
  Keep all complete four-second windows in the common declared exposure.
  Require matching start clocks and exact file-specific seizure entries.
  PN00-4, PN05-4 and PN06-5 end 20 seconds earlier in the text than in the EDF.
  Trim those tails and report a second analysis restricted to exact durations.
  A pre-fit integer clock check corrected the initial manual reading for
  PN00-4. Only PN12-3 matches exactly. Give counts alone for that check.
  Never shift an event to align with a detection. Reject censored events.
  All four files contain seizures. Alarm burden is conditional on this selection.
- ECG source is MIT-BIH DS1 only, 22 people. Use the first listed recording
  of each of the 32 Holters in the official mapping for
  [INCART 1.0.0](https://physionet.org/content/incartdb/1.0.0/).
  Keep each entire half hour. Verify patient keys in headers. Exclude the
  other 43 correlated excerpts. There is no DS2 or DS2_STRICT evaluation.
- Pin official SHA-256 inventories, require exact files, unique subjects
  and intact labels. Do not silently replace unavailable cases. Keep raw
  data, identifiers, fitted artifacts and prediction timelines local.
  No metadata, diagnosis or target outcome may tune either model.

## Locked transport

Refit once on all eligible source rows with Part 5 fixed trees, seed 42,
15 leaves, no early stopping. Use 40 iterations with balanced classes on
EEG, 50 on ECG. Exclude training guards, extras and Q. Score all target
frames or candidates before matching labels. No adaptation of model
parameters, recalibration, feature selection or threshold optimization.

- Siena uses 512 Hz scalp electrodes. Build the ordered 18 CHB derivations
  in microvolts, mapping T3/T4/T5/T6 to T7/T8/P7/P8. Require unique EDF
  labels and listed electrode indices. Use the EDF O1 at channel 5 where
  the list says "1". Apply a forward 63-tap Kaiser low-pass (100 Hz, beta
  7.5) and keep odd samples for 256 Hz. Do not compensate the FIR delay.
  Use EEGStream, probability gate .50 with the frozen past-only 75-frame
  quantile rule, and the Part 3 two-frame warning and event matching.
- INCART uses standard lead II as a proxy for modified II. Use calibrated
  mV and linear interpolation from 257 to 360 Hz at the original time
  origin. Interpolated samples require at most one source sample of
  buffering. Never extrapolate beyond the last observation. This is
  buffered offline replay. Use the Part 5 lower gate (1.8), 48 past-only
  descriptors, unweighted argmax and N/S/V/F vocabulary. Map reference
  times to nearest 360 Hz sample. Apply the established ordered one-to-one
  tolerance of 54 samples. Report extras, misses and unsupported labels.
  Match beat symbols outside the source vocabulary (including n) for
  detection only, like Q. Do not silently convert them to normal beats.
  Pre-fit annotation screening found five initial negative timestamps
  (three N, two V). Exclude and count these references before time zero
  without shifting them or changing any record. Reject other clock errors.

## Estimands

Primary EEG outcomes are event sensitivity and false alarm onsets per
scored hour. Report latency conditional on detection and time in warning.
Primary ECG outcomes are end-to-end four-class macro-F1 and V recall.
Report per-class support, precision, recall and F1, detector performance
and the 5 × 5 error matrix. Include pooled and equal-patient estimates,
nominal 95% percentile intervals from 20,000 patient draws, seed 42, and
defined denominators. Intervals condition on predictions and can be
degenerate or undercover. Quantify descriptive feature shift against the
source using Part 5 deciles and source IQR. Report every outcome regardless
of direction. No winner selection, confirmatory hypothesis or deployment claim.
