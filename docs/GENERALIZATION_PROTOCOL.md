# Part 5 · Development protocol v1

Frozen before computing new comparisons on top of Part 4 commit
`c309dd1eb5f4598be80dde55729e682f72609085`. Prior pilot outcomes are
known. This is exploratory reuse of development subjects. No external
validation, DS2 access, subject-specific tuning or selection from outer
results. Report every arm including regressions. Use seed 42, one CPU
thread, one held-out person at a time and reset state per recording.

## EEG

Use all 30 frozen CHB-MIT files with causal Part 4 preprocessing, exact
event boundaries and the original clock. Reproduce the balanced logistic
reference. Test two fixed hypotheses separately.

1. Nonlinear decision boundaries may generalize better. Fit balanced
   HistGradientBoosting with 40 iterations, 15 leaves and no early stopping.
2. Within-record change may be less sensitive to background differences.
   Append current features minus the median of up to 75 preceding complete
   rows (zero residual initially). Refit the reference logistic model.
   Include every past row regardless of labels or QC.

Use the Part 3 nested threshold grid and fallback for each arm using
only the other nine patients and their inner leave-one-patient-out fits.
Report fixed 0.50 and nested policies, event sensitivity, false/h, warning
time, delay and paired patient differences. Evaluate probability quality
on labeled windows only. All complete windows enter event scoring.
Describe chb18 and chb22 by event support, score distributions and shift
without changing any parameter. Compare background and ictal feature
distributions separately to distinguish prevalence from feature shift.

## ECG

Use only the 22 MIT-BIH DS1 recordings. Preserve the Part 4 detector and
one-to-one 150 ms matching. Score every candidate. Train on matched
N/S/V/F candidates only, with four explicit labels and no decision weights.
Fit HistGradientBoosting with 50 iterations, 15 leaves, natural frequencies
and no early stopping. Compare the seven Part 4 descriptors to a fixed
augmentation using normalized shape through the anchor, differences from
a trailing 16-candidate median template and relative rhythm and amplitude.
Use all preceding candidates including unmatched ones. The baseline uses
the detector's existing RR history. The augmented arm adds label-free
morphology adaptation. Neither model updates fitted weights at inference.

Report N/S/V and four-class macro-F1 on matched candidates, class support,
per-class precision and recall and end-to-end N/S/V/F performance including
misses and false detections. Report ventricular recall relative to all V
references. Separately test a prespecified energy multiplier of 1.8 versus
3.0 for detection only, retaining the absolute floor and refractory rule.
Never feed this secondary detector's results into classifier selection.

## Distribution and uncertainty

Within each held-out split compare feature quantiles to the corresponding
training population. Summarize mean absolute quantile displacement at
deciles 1 through 9 divided by training IQR. Omit degenerate training
dimensions and report their count. Separate marginal and class-conditional
descriptions. Test labels enter descriptive strata and outcome reporting
only. Inspect associations with failure as exploratory patterns.

Report Brier loss, log loss and ten-bin calibration error, with no post-hoc
recalibration. Keep detailed scores local. Bootstrap paired differences
by whole patient with replacement (2,000 draws), preserving both arms'
membership. Intervals condition on fitted predictions and omit refitting
variability. Never treat overlapping recordings or beats as independent.
