# Part 5 review · Development amendments

Written after the original results and before computing the amendments.
Keep the [original protocol](GENERALIZATION_PROTOCOL.md) and its measured
results intact. These are exploratory checks on reused patients. No
promotion by outer score, retuning, DS2 access or clinical interpretation.
Use seed 42, original recording resets, full exposure and original clocks.

## EEG

Reuse the one-second replay's held-out scores and corresponding **inner**
candidate summaries for each of the three original models. Validate against
the frozen cohort and the archived fixed and nested events. No classifier
or preprocessing changes. Apply both amendments separately.

1. Require at least 0.50 inner patient-mean sensitivity before applying the
   original rule and one-per-hour budget. If no eligible setting meets the
   budget, use the lowest rate among those passing the floor and flag the
   violation. If none pass the floor, use maximum positive sensitivity,
   then minimum rate, then highest threshold and flag the violation. If all
   are silent fail explicitly. This floor is an experimental constraint.
2. As a separate causal comparison, start at 0.50. After 75 prior scores
   require at least 0.50 and exceed the 95th percentile of the preceding
   75 scores. Keep the two-frame onset rule. Include all frames in history
   and never consult annotations or QC flags to generate decisions.

Report all policies, changes from the original nested policy, event-free
burden, patient variability, support, conditional latency and time in warning.
Inspect chb05, chb19 and chb18 for score saturation, alarm concentration,
QC coincidences and missed events. Do not remove exposure.

## ECG

Repeat DS1 leave-one-person-out fitting with the lower 1.8 detector and
the original 48-feature morphology model. Rebuild every candidate history
before matching, including extras. Keep the 50-iteration classifier fixed.
Compare argmax and a separate fixed decision cost (V weight two, all
others one) on identical probabilities. Report classifier and full pipeline
results, V recall, V precision, calibration on matched beats and paired
patient differences against the 3.0 morphology arm. Check high V burden
(100 or more V references, for description only), including the largest
contributor. Preserve Q exclusions, misses and false detections. No new
parameters based on observed amendments.
