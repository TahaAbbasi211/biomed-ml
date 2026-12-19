# Part 7 · Diagnostic review plan

Written after inspection of the [pilot](EXTERNAL_VALIDATION.md), before the
additional analyses below. Keep the [pilot protocol](EXTERNAL_PROTOCOL.md),
raw inputs, model settings and original results unchanged. All checks are
post hoc. No target fitting, policy search, population replacement or DS2.

1. Reproduce the two source-only fits and compare training fingerprints,
   target probabilities, clocks, labels, histories and all summary metrics.
   Check official inventories and mapping independently of result row counts.
   Block report generation on archive mismatches, invalid decision timing,
   incorrect group assignments and disagreement with reference annotations.
2. Contrast frozen Part 5 out-of-fold CHB-MIT tree scores with Siena. Count
   decision ends in half-open events, and also restrict to four-second
   frames wholly inside an event. Report score medians, maxima, fraction
   above .50, events reaching the gate, two consecutive highs and actual
   notifications. Check a fixed ±20 second expansion around all Siena
   events for clock ambiguity without changing any evaluation label.
3. For fully contained event frames compare the two sites using source
   quartiles and 1st/99th percentiles. Include amplitude, mobility, beta
   and spatial line length. Inspect raw Siena electrodes for digital
   limits and four-second constant segments. Check bipolar line length
   concentration. Compare raw scores inside each seizure with adjacent
   120-second background, avoiding any overlapping event windows.
   These associations cannot attribute a biological or technical cause.
4. For S and F separate localization losses, matched classification
   errors, false predictions on other classes and extras. Inspect matched
   class probability, top-two rank, conditional recall, timing error,
   per-person support, concentration, deletion influence and absence in
   patient resampling. Use the same 20,000 patient draws, seed 42. Check
   the effect of the 360 Hz rounding convention against a direct 150 ms
   match on the two native clocks as a diagnostic only.
5. Keep identifiers and arrays local. Report the small denominators,
   unmatched rows and competing explanations. Use future independent
   data to assess any subsequent model change.
