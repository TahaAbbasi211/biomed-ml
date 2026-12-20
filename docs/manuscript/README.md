# Manuscript review package

[Read the draft](ARTICLE.md) · [Research results](../RESULTS.md) · [Project](../../README.md)

The paper examines two retrospective external pilots with different outcomes. It does not combine modalities into one model or pool their participants. Bonn, Cleveland and annotated MIT-BIH holdout scores remain separate benchmarks. The analysis uses the [Part 10 snapshot](https://github.com/TahaAbbasi211/biomed-ml/tree/d7365752b74ea6c9e96d8eef1d2346ec3afd918b). No new target fitting, rescoring or threshold selection is required.

## Reconstruct the tables

Run from the checkout root with Python 3.12. The first two commands use the standard library only. Choose a new export directory for each run.

```bash
python scripts/build_manuscript.py --check
python scripts/build_manuscript.py --csv outputs/part11/review-tables
python -m pytest -q -rs tests/test_manuscript.py tests/test_research_docs.py
```

`--csv` writes four UTF-8 files with the displayed precision. It refuses to reuse an existing directory. The [builder](../../scripts/build_manuscript.py) reads ten public inputs. It normalizes CRLF in text files, computes each SHA-256, then hashes the sorted JSON filename-to-digest mapping. It verifies both archived protocol hashes independently. Review any discrepancy against the snapshot before updating the lock. The lock identifies input bytes. It cannot certify original run membership or an independent registration date.

### Evidence map

| Item | Public inputs and paths | Reconstruction |
|---|---|---|
| Table 1 | [Coverage](../chbmit_events_summary.json) `coverage`, [development](../generalization_review_summary.json) `ecg.detector.lower_gate`, [target](../external_validation_summary.json) `eeg`, `ecg` | Count complete EEG frames from scored seconds divided by four. Use in-range ECG references before vocabulary exclusions. Check selection against the [inventory](../CHBMIT_INVENTORY.md) and [external flow](../EXTERNAL_VALIDATION.md). |
| Table 2 | Development `eeg.tree.adaptive.pooled`, `ecg.argmax.pipeline.matrix`. Target `eeg.results.patient_bootstrap`, `ecg.results.metrics`, `ecg.results.matrix` | Recompute pooled ECG metrics from the matrices. Read EEG rates and percentile endpoints from the original reports. Keep the two patient means distinct from ratios of totals. The interval for zero hits is degenerate. The illustrative binomial upper limit is 1 minus 0.025 raised to the power 1/4. |
| Table 3 and Figure 1 | [Diagnostics](../external_review_summary.json) `eeg.chb_oof.scores` and `eeg.siena.scores` | Use observed counts, medians, quartiles and maxima for each mask. The ±20 second expansion is a sensitivity analysis. Nearby windows can contribute to more than one event. |
| Table 4 | Target `ecg.results.matrix`, `detector`, `unsupported`. Diagnostics `ecg.S`, `ecg.F` | Add each row including misses. Sum columns including extras for precision. The last row has no true class. Check errors after localization using off-diagonal entries in the first four columns. |
| Figure 2 | Target `ecg.results.metrics.*_recall` and `ecg.results.per_class` | The [Part 10 figure](../incart_recall.png) uses counts, eligible people and nominal patient bootstrap intervals. The manuscript verifies its original bytes. |
| Additional analyses | [Diagnostic plan](../EXTERNAL_REVIEW_PROTOCOL.md), `ecg.secondary_matched_confidence.incart.F`, [statistical results](../patient_statistics_summary.json) | Confidence counts exclude extras and unsupported references. See the [amended family](../STATISTICAL_REVIEW_PROTOCOL.md) for the reserved Holm slot. |

A reader can reproduce the displayed values without private files. Re-estimating patient bootstrap distributions, checking individual labels and replicating model fits require the original data and local prediction histories. The [external protocol](../EXTERNAL_PROTOCOL.md), [replay instructions](../EXTERNAL_VALIDATION.md#reproduction), [error review](../EXTERNAL_REVIEW.md) and [source processing](../CAUSAL_SIGNALS.md) describe that separate workflow. Some historical executions recorded a dirty working tree. A snapshot of aggregates cannot reconstruct the exact training checkout.

## Internal review of the evidence

The protocol and results first appeared together in [the Part 7 commit](https://github.com/TahaAbbasi211/biomed-ml/commit/7aa24bb59b541c2509135e6c890ff5363082d40c). The hash confirms which analysis plan the report references. It cannot establish when that plan was written relative to the first inspection of predictions. The manuscript distinguishes the primary pilot, the subsequent failure review and a further exploratory confidence check.

For this review we checked the stored target outputs with a separate calculation that did not import the project estimators or scoring functions. Only the aggregate comparisons are public. This check conditions on archived reference matches and predictions. It cannot detect all errors in reference labels, feature generation or model fitting.

1. **Siena.** Reconstruct alerts from score sequences at four-second boundaries. Check the preceding 75 values, reset at each file and require two consecutive high scores. Recomputing the four frame masks reproduced the counts and quartiles. One person accounted for all four false alarms. Exactly 3⁴ of 4⁴ ordered resamples omit that person. Exhaustive enumeration gave the same displayed false-alarm interval limits as the 20,000 simulated samples.
2. **INCART.** Recount the winning classes against stored candidate labels, then recover misses from reference support. The patient tables summed to Table 4. In the matched four-class subset, 640 of 680 high-scoring fusion calls were wrong. For the [native-clock check](../external_review_summary.json), compare `ecg.native_clock_matrix` with Table 4. The S and F reference rows were unchanged.
3. **Intervals.** Use sorted subject keys within each cohort. Start a fresh NumPy default generator at seed 42 for each. Draw four integer indices per Siena resample and multinomial counts with 32 equal probabilities and 32 trials per INCART resample. Weight the counts before computing pooled metrics. For the patient mean, weight individual metrics and divide by the sampled count of eligible people. All primary estimates and percentile endpoints agreed within 1e-12.
4. **Scoring sensitivity.** Compare `ecg.results.metrics.macro_nsvf` with `macro_supported` in the [pilot summary](../external_validation_summary.json). The latter averages over reference-supported classes within each person. It omits classes that only have false positives for that person. The two patient means answer different questions. Four-class macro-F1 remains primary.

For source coverage, the [Part 3 report](../chbmit_events_summary.json) supplies only the EEG frame grid, flags and exposure. The [Part 5 loader](../../src/biomed/evaluation/eeg_generalization.py) verifies the grid and substitutes causal feature arrays before model fitting. Offline scores do not enter the transfer comparison.

## Render for review

Use the project Matplotlib environment for the first command. It refreshes only the four marked blocks and the EEG plot with its checksum. Review visual differences across font or library versions. The existing ECG figure remains pinned. The optional PDF command uses ReportLab and the fonts shipped with Matplotlib. It writes to a new local file and never replaces an existing review copy.

```bash
python scripts/build_manuscript.py --build
python scripts/render_manuscript.py outputs/part11/output/pdf/biomed-ml-manuscript-reviewed.pdf
```

## Before submission

This working checklist draws on [TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378). It does not certify full adherence. The project includes detection and retrospective classification tasks.

| Review area | Current evidence | Remaining work |
|---|---|---|
| Population and sampling | Cohort flow, size limit, clock exclusions and support per endpoint | Confirm demographics, consent basis, dates and coverage with source records before making subgroup claims. |
| Predictors and outcomes | Timing, transformations, reference sources, matching rules, full matrix | Independent domain review of annotation and lead assumptions. Resolve unexplained end-clock differences where possible. |
| Statistical analysis | Frozen external outcomes, nominal intervals and post hoc diagnostics | Verify all denominators independently. Any revisions informed by these target cases need new validation cohorts. |
| Transparency | Public aggregate snapshot, protocol hashes, data terms and code | Authors must verify ethics and data-use statements, registration history, authorship, contributions, conflicts, funding, public involvement and disclosure of writing assistance. |
| Distribution | Working paper and local review PDF | Choose a venue, check citation style, obtain author approval and arrange independent review. No submission or public distribution is implied. |
