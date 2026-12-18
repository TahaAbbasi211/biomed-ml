# MIT-BIH subject-disjoint evaluation

[ECG benchmark](ECG.md) · [Model card](model_card_ecg.md) · [Measured results and split manifests](ecg_strict_summary.json)

## Scientific question

How well does the same DS1 classifier perform on recordings from people absent
from DS1? [PhysioNet's MIT-BIH introduction](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm)
identifies records 201 and 202 as coming from one male subject. The conventional
de Chazal lists put 201 in training and 202 in testing. Recording independence
prevents identical recordings crossing the boundary. Subject independence also
requires every individual to appear on only one side.

## Populations

Of 48 recordings, 102, 104, 107 and 217 are paced and excluded. The 44 remaining
records represent 43 subjects. Counts below follow the existing AAMI mapping,
window eligibility and neighbor requirements. Both protocols use all of DS1.

| Partition | Records | Subjects | Unseen in DS1 | Beats | N | S | V | F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DS1 | 22 | 22 | — | 50,969 | 45,824 | 943 | 3,788 | 414 |
| DS2 | 22 | 22 | 21 | 49,661 | 44,218 | 1,836 | 3,219 | 388 |
| Record 202 | 1 | 1 | 0 | 2,134 | 2,059 | 55 | 19 | 1 |
| DS2_STRICT | 21 | 21 | 21 | 47,527 | 42,159 | 1,781 | 3,200 | 387 |

| Protocol | Train | Test | Common records | Common subjects | Unique subjects overall |
|---|---|---|---:|---|---:|
| `conventional_de_chazal` | DS1 | DS2 | 0 | 1 (`mitbih_201_202`) | 43 |
| `strict_patient_disjoint` | DS1 | DS2_STRICT | 0 | 0 | 43 |

The exact record and subject lists are in each JSON `split_audit`. Existing
holdout YAMLs default to the conventional protocol and emit a warning. Strict
evaluation requires an explicit protocol. Its sole exclusion from DS2 is 202.

```yaml
evaluation:
  type: holdout
  protocol: strict_patient_disjoint
  train_groups: DS1
  test_groups: DS2_STRICT
```

## Identity and fit boundaries

- `datasets/mitbih.py` maps both 201 and 202 to `mitbih_201_202`. Other known
  records use `mitbih_<record>`. These local identifiers carry no demographic
  information. Unknown IDs fail resolution. Synthetic fixtures may specify
  `extra_subjects` without overriding the database map or named populations.
- `MITBIHDataset.load()` still returns X, y and record IDs. `load_with_metadata()`
  returns X, y and a frozen `SampleMetadata` of read-only NumPy vectors.
  `record:position` uses the original WFDB annotation sample at 360 Hz.
  The same index or mask selects metadata, arrays and SignalBatch rows.
  IDs are independent of leads, features, protocol and model. Duplicate IDs
  or conflicting lengths fail validation.
- Cache schema 3 stores annotation positions with records, signals and labels.
  Keys cover source root, file sizes and modification times, ordered records,
  lead selection and preprocessing. Identities are derived on load. A matching
  schema 2 cache lacks positions, so the loader regenerates rows from WFDB
  in memory and leaves the old cache intact. This costs extra time on repeated
  loads. File metadata cannot detect every content change.
- `evaluation/mitbih.py` validates canonical populations and identities before
  fitting. It rejects missing records, empty sets, unknown protocols, mismatched
  rows and strict intersections. `run_experiment` writes effective sample counts
  and a split audit. Use the dataset and metadata with direct MIT-BIH
  `run_evaluation` calls. Generic low-level holdout functions do not infer identity.
- Filtering, segmentation, R-R medians, local sequences, templates and waveform
  residuals stay within records. Feature fitting sees training rows only.
  Holdout, grouped CV, inner and outer nested CV, and OOF paths route subject
  IDs to group-aware estimators and record IDs to feature transforms. For
  direct grouped CV or OOF calls pass `groups=meta.subject_ids` and
  `feature_groups=meta.record_ids`. Bootstrap clusters are subjects. Within
  DS2 alone each cluster still corresponds to one record.
- `train_final_model` restricts either holdout to DS1 before feature fitting,
  preprocessing and model fitting. The DS1-only demo remains supported.
  Ambiguous or full-cohort MIT-BIH export is rejected. Other datasets retain
  their demo training policy. The CLI refuses to overwrite a bundle.
  New provenance records the experiment, dataset, protocol, record and subject
  lists, sample count, sample-ID digest, configuration digest and package versions.
  `independent_holdout` refers to subject separation in the designated partition
  (DS2_STRICT for DS1-only export). Conventional DS2 fails that test.
  The reserved strict list describes design intent, without certifying local
  availability or historical non-exposure. Legacy bundles have unknown fit
  membership and remain readable.

## Fixed HistGradientBoosting comparison

On 2026-12-18 we fit balanced HistGB once on the same 50,969 DS1 beats using
90 rich features and seed 42. We predicted full DS2 once, joined the strict
subset by stable IDs and checked labels. An independent strict transform and
prediction through the production holdout helpers used the frozen fit.
All 47,527 retained feature rows matched exactly across all 90 columns, with
zero predicted label mismatches. Synthetic tests also perturb 202, compare
against removal and check that deliberately pooling record contexts changes
the result for rhythm, single-lead, dual-lead and residual channels.

| Metric | Conventional | Strict | Strict minus conventional |
|---|---:|---:|---:|
| Accuracy | 0.937013 | 0.937488 | +0.000475 |
| Balanced accuracy | 0.630811 | 0.626368 | −0.004443 |
| Macro-F1 N/S/V | 0.703106 | 0.698738 | −0.004367 |
| Macro-F1 N/S/V/F | 0.655072 | 0.657717 | +0.002645 |
| S F1 | 0.187879 | 0.173519 | −0.014360 |
| S recall | 0.168845 | 0.150477 | −0.018368 |
| F F1 | 0.510972 | 0.534653 | +0.023682 |

| Class | DS2 precision | DS2 recall | DS2 F1 | Strict precision | Strict recall | Strict F1 |
|---|---:|---:|---:|---:|---:|---:|
| N | 0.961634 | 0.971573 | 0.966578 | 0.960027 | 0.973576 | 0.966754 |
| S | 0.211749 | 0.168845 | 0.187879 | 0.204893 | 0.150477 | 0.173519 |
| V | 0.947127 | 0.962721 | 0.954861 | 0.949168 | 0.962813 | 0.955942 |
| F | 0.652000 | 0.420103 | 0.510972 | 0.739726 | 0.418605 | 0.534653 |

The JSON contains both confusion matrices with true classes by row and predicted
classes by column in N, S, V, F order. Scores pool beats. Historical macro-F1
averages three class F1 scores while retaining F beats in the confusion matrix.
The four-class mean includes F even for models with zero F decision weight.
The increase in F precision outweighs the S F1 decrease in the four-class
average. Removing one recording changes case mix and support. This comparison
cannot identify the causal magnitude of leakage bias.

## Reproduction

Use an installed checkout with WFDB files under `data/ecg/mitdb/`. The paired
command disables cache writes, uses bounded CPU threads and writes
`outputs/part1a/ecg_strict_summary.json`. The published JSON is a snapshot.
The standalone pipeline command performs a separate training run if invoked.

```bash
python scripts/eval_ecg_strict.py --models hist_gb --seed 42
python -m biomed.pipeline configs/ecg_hist_gb_rich_strict.yaml
python -m pytest -q -rs
```

Other paired model keys are `rf`, `rf_plain`, `rf_rich`, `rf_dual` and `logreg`.
The ten historical holdout YAMLs each have a sibling ending in `_strict.yaml`.
All ten were validated for parameter parity. Only uncalibrated HistGB was
benchmarked here. No DS2 optimization or CNN benchmark training was performed.

## Interpretation and historical corrections

Earlier DS2 inspection influenced the class F zero-weight design. Both test
populations are internal. DS2_STRICT has subject separation but has already
contributed to earlier benchmark comparisons. It cannot provide untouched
external validation. Annotated peaks, centered windows, future R-R intervals
and full-record features also limit interpretation to offline classification.

Historical DS2 tables, configuration comments, `ecg_confusion_matrix.png`,
`ecg_model_comparison.png`, ECG importance plots, `explain_summary.json`
and nested bootstrap figures/results refer to conventional DS2 even where
old labels imply that every test subject was unseen. The earlier rationale in
`ecg_weights_ds1.json` predates the DS2 exposure correction. Original artifacts
remain unchanged.

Part 1B covers Stage B calibration and selection integrity, HistGB internal
stopping, the CNN small-group fallback and routing through generic preprocessing
pipelines that lack `accepts_groups`. Passing subjects to supported fit interfaces
does not establish patient independence inside every model. Probability-column
alignment also remains open. Part 1C covers broader paired benchmarks and
statistical comparisons.
