# Part 6 · Statistical analysis plan v1

Frozen for this analysis on top of Part 5 commit
`f350308b83bb08afa9fd118e71f20f3a02a543a3` after the development outcomes
were known. These are exploratory comparisons of fixed policies. No DS2,
external data, model selection or changes to operating points.

## Primary family

Use **candidate minus comparator**, equal weight per eligible person. One
family of eight two-sided tests at 0.05 across the four contrasts below.
Use the archived one-second EEG replay and DS1 full ECG pipeline.

| Candidate | Comparator | Primary outcomes |
|---|---|---|
| Adaptive EEG tree | Same tree at 0.50 | Event sensitivity, false alerts/h |
| Adaptive EEG tree | Adaptive logistic reference | Event sensitivity, false alerts/h |
| Lower-gate ECG morphology | Original morphology | Four-class macro-F1, V recall |
| Lower gate with V decision weight 2 | Same lower gate with argmax | Four-class macro-F1, V recall |

Enumerate all patient sign flips of the paired differences, counting ties
as extreme. Zero differences do not change the distribution. Apply Holm
step-down across all eight including ties. Interpret the null as sign
exchangeability conditional on magnitudes. Shared training subjects across
outer fits can violate independence. These diagnostics do not provide
confirmatory error control on a reused cohort. No post-selection claims.

## Uncertainty and support

Use 20,000 paired whole-patient bootstrap draws with replacement, separate
PCG64 streams spawned from seed 42 by modality. Keep all records together.
Use the same multiplicities across arms and metrics within each cohort.
Report 95% percentile intervals (linear interpolation) and Bonferroni
99.375% marginal intervals for primary contrasts. Count valid draws,
positive/negative/tied pairs and leave-one-patient-out influence on
fixed predictions. Report pooled estimates by reconstructing counts in
each draw. No beat-wise or window-wise resampling.

Secondary analyses include EEG time in warning and mean delay only on
events detected by both arms, plus ECG N/S/V macro-F1 and per-class F1,
precision and recall. Report event coverage and absent reference classes.
Keep N/S/V/F macro denominators fixed and zero undefined class F1 as in
Part 5. Show a supported-class-only sensitivity analysis using true support.
Undefined ratios stay missing. Omit only undefined patient values from
each mean and report draws with no eligible cases. Match recordings, event
intervals, exposure, true class counts and subjects. When detectors differ,
pair patients on common references, never candidate rows across gates.

## Training composition and interpretation

Use three seeded round-robin pairings of held-out patients per cohort.
Each person is tested once per round with a different excluded partner.
Refit the adaptive EEG tree on the other eight people and the 1.8 ECG
morphology classifier on the other twenty. Use the same probability
outputs for both decision rules on each refit. Keep hyperparameters and
seed fixed. Report per-round patient means and average within-patient
ranges. These fits probe training-set composition at a smaller training
size. Neither the rounds nor the resulting rows are independent trials.

For an offline importance control use the first round only. Within each
held-out recording jointly shuffle complete contiguous blocks of 15 EEG
frames or 16 ECG candidates, keeping any tail fixed. Repeat five times.
Compare EEG labeled-window Brier loss for amplitude/line length and band
powers, and matched ECG Brier loss for rhythm and normalized morphology.
Report the patient distribution of mean loss increases. This diagnostic can
break temporal associations. It does not simulate deployment or establish
causal feature effects. Preserve legacy analyses for reproducibility.
