# Part 0 — Scientific and engineering audit

**18 December 2026 | Baseline commit 3e2db30451cca589c8b60b469d60f4cf719824f7**

> Historical review. All findings and source line numbers describe the baseline before Part 1A. See [strict ECG evaluation](../ECG_STRICT.md) for subsequent corrections.

The [machine-readable baseline](baseline_summary.json) contains aggregate dataset counts, split membership, bundle hashes, original and reproduced scores, deltas, test coverage and the issue index. The [stage tracker](../../IMPLEMENTATION_PROGRESS.md) records progress.

## 1. Executive summary

Five lightweight benchmark results reproduced at published precision. The numerical agreement supports the local implementation baseline. It does **not** establish prospective performance on new patients.

* **One shared ECG subject invalidates the strict holdout claim.** The 44 non-paced records represent 43 people. Only 21 of the 22 DS2 people are new to DS1. The stored HistGB and a fresh DS1 fit agreed on all DS2 classifications. With the identical fitted model, removing record 202 changes three-class macro-F1 from 0.7031 to 0.6987. This is a case-mix sensitivity analysis.
* **A second, distinct issue affects Stage B.** The apparent outer validation for calibration and decision weights reuses base predictions generated across the whole development cohort. The general nested CV engine does separate inner and outer fits.
* **CHB-MIT supports a selected-window benchmark.** The entire local sample consists of seizure-bearing files. The reported windows cover only a subset of 19.27 recorded hours. No continuous alarm metric was estimated. Expansion requires adjudication of annotation gaps, explicit patient identity and more disk.
* **The tests pass, yet important contracts remain untested.** 125 passed, including four PyTorch tests. Statement coverage was 92.44% for the package. High coverage coexists with unchecked identity assumptions, internal validation dependencies and upload context changes.
* **Decision.** Preserve this commit as a historical comparator. Repair identity and development isolation before selecting another model. Keep alarm, streaming and clinical claims out of scope until separate validation.

### Audit boundary and evidence

Part 0 compared source code, installed dependencies, local data and historical outputs. External checks used public text manifests, checksums and case summaries. The audit did not change production code, install dependencies or download signal data.

The public snapshot omits host details, temporary files, cache filenames and individual recording inventories. Integrity checks included Git diffs, file size and modification time comparisons and official raw-data hashes where available.

### Reviewer scores

These are judgment scores on a 0–10 scale for the audited commit. A score of 5 means usable for exploratory work with major constraints. A 10 would require independent, comprehensive evidence for the rated dimension.

| Dimension | Score | Main evidence |
|---|---:|---|
| Software architecture | 7 | Reusable factories and split helpers, overloaded group identity and script-specific workflows |
| Code quality | 7 | Modular code and defensive checks, weak schemas, edge cases and duplicated evaluation paths |
| Scientific methodology | 5 | Grouped internal comparisons, invalid strict ECG holdout and selected CHB windows |
| Statistical validity | 5 | Verified paired and clustered calculations, compromised Stage B nesting and conditional uncertainty |
| Reproducibility | 7 | Five matches locally, incomplete installation and training provenance |
| Test quality | 7 | 125 passing tests and high package coverage, missing identity and temporal contracts |
| Documentation | 6 | Detailed cards and protocols with incompatible independence, label and selection claims |
| Research readiness | 5 | Stronger evidence for retrospective benchmarking than for a confirmatory study |
| Clinical evaluation maturity | 2 | No external or prospective validation, continuous alarm endpoints or validated deployment inputs |

## 2. Repository architecture

| Component | Verified behavior and scope |
|---|---|
| `src/biomed/datasets/`, `data.py` | Four dataset adapters return X, y and a single optional groups vector. SignalBatch supports N×C×T signals plus auxiliary columns and names. No independent subject, recording, time or provenance fields. |
| `features/`, `preprocessing.py` | Extractor interface with optional state, CombinedFeatures composition, waveform and auxiliary merging. Heart preprocessing uses sklearn transformers. |
| `models/` | Registry of six keys for scaled logistic regression, SVC, balanced RF, smaller ECG RF, HistGB and a PyTorch 1D CNN. Weighted decision and group-aware calibration wrappers. |
| `pipeline.py:24-165,168-260` | YAML safe loading, registry lookups, label conversion, feature and model factories, evaluation dispatch, fold CSV and JSON summaries. CV is the default. Nested runs save bootstrap results only when saving with n_boot. |
| `evaluation/` | CV, repeated splits, holdout, nested selection, out-of-fold (OOF) scores, metrics and clustered or paired bootstrap. LOPO lives in a script. |
| `train.py:12-47`, `inference.py:7-117`, `app/streamlit_app.py` | Full scoped dataset fitting and joblib serialization, numeric text parsing, probability and class calls, Streamlit EEG and ECG demo. Evaluation and export are separate workflows. |
| `compare.py:30-53,67-95`, `explain.py` | Loads one-level summary files, skips malformed entries and permits metric sorting across different protocols. Held-out permutation and optional SHAP helpers. |
| `configs/`, `scripts/` | 35 YAMLs, 11 scripts for download, health, figures, gamma ablation, EEG and CHB evaluation, nested bootstrap, explanation and two DS1 tuning workflows. |
| `notebooks/` | Four Bonn notebooks with 4, 5, 4 and 7 cells respectively. Exploration, features, modeling with a deliberately leaky comparison, then grouped OOF curves, a threshold sweep and a separate group holdout. Inspected without execution. |
| `tests/`, `.github/workflows/tests.yml` | 21 test modules. Ubuntu, Python 3.12, requirements plus editable install and pytest on push and pull request. |
| `docs/`, `outputs/`, `models/` | Four model cards, three modality reports, limitations, figures and six historical JSONs. Local outputs include 35 pipeline fold/summary pairs, a gamma ablation summary, health report and ECG weight JSON. Two tracked demo bundles. |

The historical outputs include ECG DS1 CV and DS1→DS2 variants, general and restricted Bonn tasks, CHB four-model CV, and Heart default and nested runs. See `history` for every folder, score set, feature count and summary digest. The gamma ablation uses a different schema. Raw data except Heart and local outputs are ignored. The repository alone cannot rebuild all tables.

## 3. Environment inventory

| Item | Observed |
|---|---|
| Runtime | Windows, CPython 3.12.10, biomed 0.1.0, PyTorch 2.15.0+cpu |
| Scientific stack | NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1, WFDB 5.16.0, matplotlib 3.11.2 |
| Other | joblib 1.6.0, PyYAML 6.0.3, Streamlit 1.67.0, pytest 9.2.0, coverage 7.17.3, pytest-cov 7.1.0. SHAP absent. |

Installed direct requirements matched the two requirements files. `python -m pip check` reported no broken requirements. The system interpreter also discovers unrelated plugins. The package metadata requires Python ≥3.12 and provides optional dl and explain extras. It omits core dependencies and leaves optional versions broad. No clean-machine, other-version or GPU compatibility test was performed. Do not infer joblib portability from successful local loading.

## 4. Dataset inventory

Counts include hidden-from-Git local data. Sizes below are logical bytes. Exact duplicate checks cover the indicated representations, without near-duplicate or physiological artifact adjudication.

| Local root | Files | Bytes including caches | Available observations | Gaps and readiness |
|---|---:|---:|---|---|
| `data/eeg` | 501 | 2,753,366 | 500 MAT excerpts plus a conversion script, 11,500 windows | All five sets readable. No subject map, continuous sessions or cache. |
| `data/ecg` | 152 | 651,548,597 | 48 WFDB triples, eight beat caches, 100,630 eligible beats | All 144 raw files verified. Suitable for reanalysis after split specification. |
| `data/chbmit` | 31 | 1,047,913,255 | 20 EDFs, 10 summaries, one window cache, 4,037 selected windows | No seizure-free file, no local seizure sidecars. Continuous evaluation unavailable. |
| `data/heart` | 1 | 18,839 | 303 rows by 14 columns | Usable for internal row CV. No identifiers, external cohort, waveform rate or cache. |

### Bonn EEG

`src/biomed/datasets/eeg_bonn.py:8-20,33-91` discovers MAT or TXT files in `data/eeg/raw/{S,F,N,O,Z}`. All 500 local MAT arrays have 4,097 samples. Each set has 100 files. Integer division yields 23 adjacent non-overlapping 178-sample windows per file, discarding three samples per file (1,500 total). At the configured 173.61 Hz a segment lasts 1.025 s. Labels S=1, F=2, N=3, O=4, Z=5 each have 2,300 windows. Binary seizure prevalence is 20%. S/F/N has 6,900 windows and S/F has 4,600. There are 500 unique signal hashes, 500 group keys, no duplicate numeric windows and no nonfinite values. Labels come from directories. No event annotations are used.

The [original study, section II](https://www.upf.edu/documents/229517819/232450661/Andrzejak-PhysicalReviewE2001.pdf/0e9a54b8-8993-b400-743e-4d64fa29fb63#page=2) describes five healthy volunteers and five patients, with surface Z/O and intracranial N/F/S segments. These are selected excerpts. The number of original continuous sessions and local per-person membership are unknown. The [author distribution](https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi) says identities are unavailable, describes 4,096 samples and distinguishes downloaded signals from a 40 Hz analysis filter. The local MATs and `data/eeg/raw/N/convert_txt_to_mat.m` cannot establish a hardware 40 Hz cutoff or resolve that length discrepancy. The gamma ablation measures model sensitivity, without proving acquisition history. See docs/model_card_eeg.md:24-31,158-168, docs/LIMITATIONS.md:12-16, docs/EEG.md:32,65 and scripts/make_figures.py:23-25. Calling F a tumor and N healthy is unsupported. Subject leakage is possible but unmeasurable here.

### MIT-BIH Arrhythmia

`data/ecg/mitdb` holds 48 each of .hea, .dat and .atr (93,857,066 bytes). All matched [official SHA-256 values](https://physionet.org/files/mitdb/1.0.0/SHA256SUMS.txt). WFDB reads succeeded, signals were finite and annotation indices ordered and in bounds. All included signals have two channels, 650,000 samples per channel and 360 Hz. The [PhysioNet directory](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm) identifies 47 people in the 48 records and explicitly links 201 with 202.

* Excluded by default as paced records — 102, 104, 107, 217. Providing records explicitly bypasses default discovery and exclusions.
* DS1 — 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230.
* DS2 — 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234.

| Partition | Retained | N | S | V | F | People |
|---|---:|---:|---:|---:|---:|---:|
| DS1 | 50,969 | 45,824 | 943 | 3,788 | 414 | 22 |
| DS2 | 49,661 | 44,218 | 1,836 | 3,219 | 388 | 22, of whom 21 unseen |
| Union | 100,630 | 90,042 | 2,779 | 7,007 | 802 | 43 |
| 201 | 1,961 | 1,633 | 128 | 198 | 2 | Shared |
| 202 | 2,134 | 2,059 | 55 | 19 | 1 | Shared |
| DS2 excluding 202 | 47,527 | 42,159 | 1,781 | 3,200 | 387 | 21 |

`mitbih.py:11-31,89-106,141-182` maps N/L/R/e/j to N, A/a/J/S to S, V/E to V and F to F. Paced, fusion-paced and unclassifiable symbols mapped to Q can still supply RR neighbors. Other symbols are ignored. Of 100,733 mapped annotations in the 44 records, only interior non-Q beats with complete windows survive. Record 201 has 2,039 annotations and 1,963 mapped beats. Record 202 has 2,146 and 2,136 respectively. Its retained beats are 4.2971% of DS2. There were 12,451 adjacent retained beat pairs less than 200 samples apart, 7,152 in DS1 and 5,299 in DS2. This within-record correlation matters for uncertainty and row validation. Exact input-row duplicates were zero.

MLII is available in all 44, second in record 114. The complementary lead is V1 in 38, V5 in three, V2 in two and V4 in one. `secondary` prefers unused V1 then another channel. Templates and RR references normalize within each record. No cross-record global beat template was found. The eight NPZs include v1 and v2 single-lead and v2 dual-lead variants for all or subsets. Rebuilt v2 full single-lead X, y and groups exactly matched the cache. Other cache shapes and label counts were inspected, without asserting bytewise equivalence for every representation.

### CHB-MIT scalp EEG

The local cases are chb01, chb02, chb03, chb05, chb08, chb11, chb18, chb19, chb20 and chb22. Each has two seizure-bearing files and one summary, totaling 909,284,499 raw bytes. Checks against the [official hashes](https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt), EDF payload lengths, summary coverage, interval bounds and actual uncached processing passed. The cache matches rebuilt X, y and groups. No nonfinite or exact repeated 18-channel selected window was found.

* 69,371 s = 19.2697 h summed file duration, excluding gaps. There are 21 events with summed annotated duration 1,452 s. These files do not establish continuous inter-file coverage.
* Ten files have 23 signals and ten have 28. All sampled at 256 Hz, with the 18 requested bipolar derivations in µV. Every file has duplicate T8-P8 labels. The digital arrays of each duplicate pair were equal. The reader picks the first exact match then allows numbered suffixes. Other montages remain unverified.
* The [PhysioNet description](https://physionet.org/content/chbmit/1.0.0/) links chb01 and chb21. The latter is absent locally. The default downloader selects 10 cases, whereas the loader scans all matching directories unless given a list. A future copy of chb21 would be assigned another group.
* The release overview says 664 files and 129 positive files. The [actual RECORDS manifest](https://physionet.org/files/chbmit/1.0.0/RECORDS) and checksum list both contain 686 EDFs. [RECORDS-WITH-SEIZURES](https://physionet.org/files/chbmit/1.0.0/RECORDS-WITH-SEIZURES) has 141 nonblank entries. The complete **text metadata** check found 676 summary entries, 198 parsed events and 141 positive files, matching the sidecar names. Of 666 missing EDFs, 121 are positive by summary, 535 explicitly seizure-free and 10 unknown. Fourteen case directories are absent. No external EDF was fetched.
* The [chb07 summary](https://physionet.org/files/chbmit/1.0.0/chb07/chb07-summary.txt) and sidecar list indicate 19, while the positive file list indicates 18. The [chb24 summary](https://physionet.org/files/chbmit/1.0.0/chb24/chb24-summary.txt) lacks files 02, 05, 08, 10, 12, 16, 18, 19, 20 and 22. Adjudicate discrepancies and unknowns before assigning labels. These gaps concern future expansion. All local EDFs have summary entries.

### UCI Cleveland Heart Disease

`data/heart/heart.csv` has 303 rows, 13 predictors and target counts 164 zero, 139 one. Six missing values (ca 4, thal 2), no missing targets, no exact duplicate rows or predictor vectors. `datasets/heart.py:7-35` selects predictors by name and converts nonnumeric inputs to missing values. `preprocessing.py:9-21` applies median imputation and scaling to five numeric columns, mode imputation and unknown-tolerant one-hot encoding to eight categorical columns. Logistic regression scales the resulting matrix again, including indicators. Fits are fold-local. Target inclusion and whole-table imputation were not observed. Patient uniqueness is assumed. The local file cannot establish the exact source transformation, measurement timing or whether every predictor is available at a proposed clinical decision point. Verify the use of ca and thal for any early-screening endpoint.

## 5. Existing capabilities

* **Tasks.** Bonn binary, five-class, S versus F/N and S versus F, ECG N/S/V/F beat classification, CHB binary window detection and Cleveland binary classification. `pipeline.make_target` uses positive_labels or integer multiclass labels. `features/combined.py:7-74` merges dense or multimodal outputs and propagates statefulness.
* **Models.** `models/sklearn_models.py:10-29` provides balanced scaled LR, probabilistic SVC, balanced 300-tree RF, 50-tree ECG RF with minimum leaf size five, configurable HistGB and CNN. The CNN uses three convolution blocks, normalization, pooling, optional auxiliary branch, dropout, cross-entropy, AdamW and validation loss stopping (`torch_cnn.py:83-124,180-304`). Prediction runs in batches on CPU after training.
* **Selection and uncertainty.** Grouped or stratified folds, repeated CV, group holdout, nested grids, class weights, OOF calibration, weighted argmax, conditional percentile CIs, paired score differences, LOPO scripts and deliberately ungrouped controls. No general alarm-threshold calibration workflow.
* **Explainability.** `explain.py:16-36,73-202,246-288` supports class/macro scorers, grouped held-out fold importance, single holdout multiple metrics and optional RF TreeSHAP. `scripts/explain_models.py:45-91,116-180,231-256` uses Bonn and Heart held-out folds and the stored ECG classifier on DS2. SHAP is unavailable locally and the helper rejects HistGB. The tests mock SHAP. Permutation results are predictive associations.
* **Bundles.** `models/eeg_random_forest.joblib` (1,968,675 bytes) is binary, 21 features, 178-sample inputs, documented full-Bonn demo scope. `models/ecg_hist_gb_rich_ds1_cv.joblib` (390,523 bytes) is a four-class balanced HistGB with 90 features and stored segment_len 202 including RR. The DS1 YAML explicitly restricts the dataset. Neither artifact stores an auditable training-row manifest. The filename suffix cv does not represent an ensemble of CV predictions. No local Heart, CHB or CNN bundle was found.

## 6. Test baseline

Ran `python -m pytest -q -rs` with `PYTEST_ADDOPTS` providing an isolated basetemp and cache, JUnit XML and `--cov=biomed --cov-report=json:...`. COVERAGE_FILE and MPLCONFIGDIR pointed under the audit directory. Process-only OMP/MKL/OpenBLAS thread caps were 3/1/1. This was an instrumented run, so elapsed time includes coverage.

| Passed | Standard | PyTorch | Failed | Errors | Skipped | Warnings | Seconds | Statement coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 125 | 121 | 4 | 0 | 0 | 0 | 1 | 245.60 | 2,483 / 2,686 (92.44%) |

The sole warning came from dash/testing/plugin.py:104 using a deprecated pytest hook declaration (PytestRemovedIn10Warning). No failure cause applies. All four `tests/test_torch_cnn.py` cases ran, including serialization, hybrid signals, group checks and end-to-end synthetic CV. JUnit independently confirms the 121+4 reference. Streamlit smoke tests rendered the tabs. Exact per-module details are in JSON.

Coverage excludes app, notebooks and scripts from its denominator, even where tests invoke them. Branch coverage is unknown. Gaps include `train.py` at 58.1% (CLI lines 37-48,52), bootstrap 84.6%, explain 86.3%, combined features 86.0%, CNN 89.2%, CHB loader 89.9%. CHB negative-only sampling at line 317 and resampling fallback at 273-275 are uncovered. The suite relies heavily on synthetic data and mocked splits. It lacks real identity-map checks, nested provenance tracing, suffix invariance, continuous alarm fixtures, strict bundle-input parity and a pinned scientific smoke benchmark. See the regression table below.

## 7. Scientific findings and issue register

Severity reflects impact on a claim or workflow. CRITICAL invalidates a primary claim, HIGH can materially change interpretation or block evaluation, MEDIUM affects scope, reliability or a supported edge case, LOW is localized. INFORMATIONAL observations appear in the narrative. P0 precedes further claims in the affected area, P1 precedes expanded experiments, P2 is hardening. The 37 entries include 8 confirmed bugs, 13 observed methodological limitations, 5 documentation inconsistencies, 8 potential risks and 3 future improvements. The first three categories form the 26 confirmed findings in JSON. This counts distinct issues, including documentation consequences and underlying defects separately.

| ID | Severity | Category | File | Lines | Finding | Scientific Impact | Recommended Fix | Priority |
|---|---|---|---|---|---|---|---|---|
| SCI-001 | CRITICAL | Confirmed bug | `src/biomed/datasets/mitbih.py` | 33-39,58,208-219 | MITBIHDataset.load emits record IDs as split IDs. DS1 201 and DS2 202 share a person. | All DS2 comparisons fail strict subject independence. | Separate record and subject keys. Reject cross-side subject intersections. | P0 |
| SCI-002 | HIGH | Confirmed bug | `scripts/tune_ecg_class_s.py` | 131-188,312-358 | analyze_oof_model re-splits a single OOF matrix. Training scores of the second stage depend on outer test labels through base fits. | DS1 Stage B nested performance lacks independent outer evaluation. | Regenerate grouped inner OOF scores per outer training partition and freeze the full downstream rule. | P0 |
| SCI-003 | HIGH | Methodological limitation | `src/biomed/datasets/chbmit.py` | 21-34,293-332,371-385 | DEFAULT_COHORT_FILES selects only seizure files. _extract_file_windows uses labels to thin negatives across every split and drops timestamps. | CHB metrics describe sampled windows. Alarm burden and operational precision are unidentified. | Retain continuous test coverage and file timing. Restrict any sampling to training. | P0 |
| SCI-004 | HIGH | Confirmed bug | `src/biomed/datasets/chbmit.py` | 170-191,370-374 | load maps an absent summary entry to an empty event list. parse_summary ignores declared counts. | Expansion can silently label unknown files as background. Ten official EDFs lack entries. | Require reconciled signed-off annotation status. Quarantine missing or inconsistent entries. | P0 |
| SCI-005 | HIGH | Potential risk | `src/biomed/datasets/chbmit.py` | 21-35,225-249,385 | _discover_patient_files scans all case folders and load uses folder IDs. No chb01/chb21 canonicalization. | Future patient CV, LOPO and CIs may count one person twice. Current subset avoids the pair. | Freeze a case manifest and a subject map across all splitters. | P0 |
| SCI-006 | HIGH | Methodological limitation | `src/biomed/datasets/mitbih.py` | 44-46,141-177 | _beats_of_record filters the entire signal and needs reference annotations, a post-R segment and the next RR. | Every supplied ECG result is retrospective and conditional on reference beat localization. | Define prediction time, a detector, one-sided filtering and past-only context as a separate protocol. | P1 |
| SCI-007 | HIGH | Methodological limitation | `src/biomed/datasets/chbmit.py` | 258-291 | _preprocess_signal applies forward-backward filtering before windowing. | All CHB scores use future samples. A 4-second feature window alone gives no online latency guarantee. | Specify state, antialias filter, warm-up, gap resets and delay. | P1 |
| SCI-008 | MEDIUM | Methodological limitation | `src/biomed/models/sklearn_models.py` | 22-24 | MODELS hist_gb retains automatic row validation. The stored ECG estimator stopped at 36 iterations. | DS1 early stopping mixes correlated beats from every record. Outer DS2 is separate from this step. | Use grouped validation or choose iterations inside grouped training CV. | P1 |
| SCI-009 | MEDIUM | Methodological limitation | `src/biomed/features/signal.py` | 79-101 | SignalWaveformFeatures.fit uses outer training data before CNN validation or internal calibration splits. | CNN internal validation covariates influence scaling, including ECG calibrated inner OOF. Outer test scaling is isolated. | Fit normalization within each inner training set, including early stopping. | P1 |
| SCI-010 | MEDIUM | Confirmed bug | `src/biomed/models/torch_cnn.py` | 40-76,133-134 | _make_val_split falls through to row shuffling for fewer than four groups when n is at least eight. | Small grouped CNN validation can leak subjects despite the documented contract. | Use a valid group split or explicitly disable validation. | P1 |
| SCI-011 | MEDIUM | Confirmed bug | `src/biomed/pipeline.py` | 80-91 | make_model_builder can wrap a grouped calibrator in an sklearn pipeline. fit_model only checks the top-level flag. | Optional preprocessing can silently switch internal calibration to rows. No shipped calibrated YAML combines them. | Route groups explicitly and fit preprocessing inside calibration folds. | P1 |
| SCI-012 | MEDIUM | Methodological limitation | `src/biomed/datasets/eeg_bonn.py` | 61-91 | BonnEEGDataset.load groups by excerpt stem. Person and session identity are unavailable. | All Bonn CV and cluster intervals support excerpt-level inference only. Acquisition context may separate classes. | Keep the scope explicit and validate on a subject-identified cohort. | P1 |
| SCI-013 | HIGH | Methodological limitation | `app/streamlit_app.py` | 114-125,163-189,219-224 | Uploaded beats share one synthetic group and can use constant RR without the training filter. EEG averages all window scores at 0.5. | ECG features vary with file composition. A short seizure-like EEG interval can be diluted by averaging. | Specify upload provenance, ordered single-record context and units. Present per-window outputs and abstain on unsupported inputs. | P1 |
| STAT-001 | MEDIUM | Methodological limitation | `src/biomed/evaluation/bootstrap.py` | 255-314,374-449 | bootstrap_metric_ci and paired_bootstrap_diff resample fixed predictions. Cluster draws pool rows. | Reported intervals condition on fitted predictions and give more influence to larger records. | Declare estimand and add patient-average results and repeated outer fits where feasible. | P1 |
| STAT-002 | MEDIUM | Methodological limitation | `src/biomed/evaluation/bootstrap.py` | 427-442 | paired_bootstrap_diff doubles the smaller uncentered bootstrap sign tail with a plus-one adjustment. | Many exploratory contrasts and metrics lack multiplicity control. Nominal significance is fragile. | Predeclare primary contrasts, show intervals and use a justified null procedure and multiplicity plan. | P1 |
| STAT-003 | MEDIUM | Methodological limitation | `src/biomed/evaluation/bootstrap.py` | 88-113,265-273,380-390 | _metrics_from_cm_batch fills unsupported class scores with zero. AUC drops single-class draws. | Rare-class intervals mix zero conventions with variable valid draw counts. | Report support, absent-class rates and metric-specific missingness rules. | P2 |
| STAT-004 | MEDIUM | Methodological limitation | `src/biomed/explain.py` | 73-115,158-202 | permutation_importance_multi and cv_permutation_importance shuffle individual rows across groups. | ECG, EEG and CHB importance can reflect subject differences and impossible feature combinations. | Add within-record and block permutations, correlated sets and subject variability. | P2 |
| STAT-005 | HIGH | Methodological limitation | `docs/ECG.md` | 52-68,72-92,101-109 | The text acknowledges prior DS2 influence on fixing F weight zero. Many candidates share the holdout. | A fully prospective claim for the threshold family is unsupported. Exact selection history is unknown. | Version prior decisions, freeze endpoints and evaluate on an untouched cohort. | P0 |
| STAT-006 | MEDIUM | Methodological limitation | `src/biomed/evaluation/metrics.py` | 28-43 | compute_metrics averages configured labels only. Four ECG configs also suppress F in predict. | The headline ECG macro score omits F performance. Zero weight changes other class errors. | Show both three- and four-class macro scores with per-class support and the decision rule. | P1 |
| ENG-001 | HIGH | Potential risk | `src/biomed/train.py` | 12-33,41-46 | train_final_model fits every loaded row and does not apply holdout masks or nested choices. Output names are reused. | Passing the ECG holdout YAML trains on DS2 too. Existing DS1-specific bundle matched a DS1 fit. | Require explicit fit population and parameters, immutable paths and bundled provenance. | P0 |
| ENG-002 | MEDIUM | Potential risk | `src/biomed/datasets/mitbih.py` | 184-218 | load builds cache keys without raw content, root identity or annotation hashes. Sibling roots share the cache directory. | Edited or alternate WFDB data can return stale beats. No stale full single-lead cache observed. | Key by manifest, mapping and transform version. Write atomically. | P1 |
| ENG-003 | HIGH | Future improvement | `src/biomed/features/eeg_multichannel.py` | 160-187 | MultiChannelEEGFeatures.transform casts the entire tensor to float64 before chunking. CHB loader accumulates all windows. | Continuous full-cohort preprocessing exceeds local memory. | Read bounded EDF blocks and write features and indices incrementally. | P1 |
| ENG-004 | MEDIUM | Confirmed bug | `src/biomed/pipeline.py` | 174-188,223-233 | run_experiment counts placeholder feature names before stateful fitting. | Saved CHB CNN reports one feature and dual ECG CNN reports 17. Input dimensions are ambiguous. | Persist fitted signal shape, auxiliary dimension and feature schema separately. | P2 |
| ENG-005 | MEDIUM | Confirmed bug | `src/biomed/models/weighted.py` | 21-35 | WeightedDecisionClassifier exposes compact classes_ but padded probability columns. | A missing middle class silently misaligns multiclass OOF or nested probabilities. | Enforce an explicit class vocabulary and consistent column mapping. | P1 |
| ENG-006 | LOW | Confirmed bug | `src/biomed/data.py` | 77-87 | SignalBatch.__getitem__ converts index -1 to an empty slice. | Last-sample access silently returns no rows. Standard CV uses arrays. | Normalize negative indices and validate bounds. | P2 |
| ENG-007 | MEDIUM | Potential risk | `src/biomed/inference.py` | 7-30,48-94 | parse_signal accepts nonfinite floats. Both parsers materialize entire text and have no project-level resource limits. | Malformed or oversized uploads can yield unstable scores or exhaust memory. | Bound bytes and samples before parsing, validate finite range, shape and sampling metadata. | P1 |
| ENG-008 | MEDIUM | Potential risk | `src/biomed/pipeline.py` | 37-46,108-124,219-257 | load_config lacks a full schema and run_experiment overwrites named results without full run context. | Typos, partial splits and stale outputs can appear comparable. | Validate cross-field constraints and save resolved config, split IDs, code, environment and data digests per run. | P1 |
| ENG-009 | MEDIUM | Potential risk | `pyproject.toml` | 5-15 | Project metadata lists only extras and omits core runtime requirements. | A clean package-only install may fail on import. The documented requirements workflow worked locally. | Declare runtime dependencies and maintain a tested lock including optional environments. | P2 |
| ENG-010 | MEDIUM | Potential risk | `src/biomed/datasets/chbmit.py` | 51-83,113-136,158-166 | _match_channels chooses the first duplicate. read_edf skips unit checks and tolerates a zero digital range. | New montages may silently change amplitude or channel meaning. Local duplicate samples agreed. | Audit raw channel indices, dimensions, gain, polarity and aliases per file. | P1 |
| ENG-011 | MEDIUM | Potential risk | `src/biomed/datasets/mitbih.py` | 86-106,125-153 | _resolve_channels silently falls back while _lead_names preserves requested names. FS is constant. | Alternative leads or rates can be misrepresented on expansion. All retained local records have MLII. | Validate rate and log actual channels and fallback decisions. | P2 |
| DOC-001 | HIGH | Documentation inconsistency | `docs/model_card_ecg.md` | 7-9,25-35,83-86,103-114,158-164 | The card calls DS2 strictly unseen despite the 201/202 alias. | Readers and UI users can mistake record independence for new-subject validation. | Synchronize cards, figures, JSON and UI wording with a verified split manifest. | P0 |
| DOC-002 | MEDIUM | Documentation inconsistency | `docs/CHBMIT.md` | 21-32,54-66,115 | The text implies two patients per fold, an unconditional guard and causal features without distinguishing upstream filtering. | Fold variability, inclusion rules and latency can be misread. | Publish actual fold IDs, guard precedence and offline processing scope. | P1 |
| DOC-003 | MEDIUM | Documentation inconsistency | `app/streamlit_app.py` | 20-25 | EEG_CLASS_NAMES labels Bonn F as tumor and N as healthy. The study distinguishes seizure focus and contralateral recordings. | An anatomical comparison is presented as an unsupported diagnosis. | Use source-defined labels and document conversion and filter provenance. | P1 |
| DOC-004 | MEDIUM | Documentation inconsistency | `scripts/select_ecg_weights.py` | 36-40 | The rationale asserts the opposite decision chronology to docs/ECG.md. Stage B tables also attach fixed weights to varying fold rules. | Protocol provenance is internally inconsistent. | Distinguish prior knowledge, per-fold tuning and final locked settings. | P1 |
| DOC-005 | LOW | Documentation inconsistency | `src/biomed/models/calibrated.py` | 82-87,108-119,145-149 | The sigmoid description specifies log odds but implementation uses log probabilities. | An independent reimplementation can produce different calibration. | Document the exact covariate and multiclass normalization. | P2 |
| TEST-001 | MEDIUM | Future improvement | `tests/test_mitbih_subset.py` | 10-33 | Tests replace real split lists and do not enforce subject identity across the benchmark. | The main scientific defect passes CI. | Add metadata-only cohort contract tests and versioned numerical regression fixtures. | P0 |
| TEST-002 | MEDIUM | Future improvement | `.github/workflows/tests.yml` | 8-21 | The single Ubuntu job omits dl, explain and coverage extras and has no Windows matrix. | CNN regressions can skip, and SHAP and platform behavior lack continuous checks. | Add optional CPU, Windows, packaging and local-only dataset jobs. | P2 |

### Regression checks by issue

| ID | Proposed test or acceptance check |
|---|---|
| SCI-001 | Run the real manifest and a two-record alias fixture. Legacy mode must flag one conflict and strict mode must reject it. |
| SCI-002 | Trace base-fit IDs for each calibration row. Perturb outer labels with splits fixed and assert the learned rule remains identical. |
| SCI-003 | A seizure-free hour must retain 900 test windows, with explicit gap and boundary masks. |
| SCI-004 | Differentiate declared zero, absent filename, duplicate key, out-of-bounds intervals and missing time pairs. |
| SCI-005 | Include both cases in a synthetic tree, keep them together and report one cluster. |
| SCI-006 | Change the signal suffix and future annotations. Issued online decisions must stay fixed. |
| SCI-007 | Compare streaming chunks with single-pass causal output and test a future impulse. |
| SCI-008 | Check actual validation subjects and indices above the automatic size threshold. |
| SCI-009 | Inject an extreme validation-only offset and compare fitted means and scales. |
| SCI-010 | Test one, two and three groups including class-poor groups. |
| SCI-011 | Spy on calibration splits with standard_scaler plus weighted calibration and verify isolation. |
| SCI-012 | Assert 500 distinct groups, 23 windows each, no shared file and no claim of known subject independence. |
| SCI-013 | Check identical full-record features through both paths and show partial-context warnings and a sparse positive EEG example. |
| STAT-001 | Unequal-sized clusters must distinguish pooled and equal-person metrics. Compare with explicit cluster draws. |
| STAT-002 | Test ties, reversed model order, simulated nulls and a family of dependent comparisons. |
| STAT-003 | Compare all-negative draws with known label support and verify valid counts. |
| STAT-004 | A subject-constant feature should have zero within-subject shuffle effect. |
| STAT-005 | Record a dated protocol and reject tuning access to evaluation partitions. Validate grid provenance. |
| STAT-006 | Check a confusion matrix containing F errors and compare weighted and raw decisions. |
| ENG-001 | A holdout export must refuse ambiguous scope or prove the training manifest excludes every test subject. |
| ENG-002 | Mutate one annotation and compare two sibling roots with matching record names. |
| ENG-003 | Profile peak memory on long records and check chunk boundary equivalence. |
| ENG-004 | Check stored dimensions against 18 by 512 and 4 by 200 plus 15. |
| ENG-005 | Fit labels 0 and 2, align to four classes and verify mass remains in column 2. |
| ENG-006 | Check last element, out-of-range errors and auxiliary alignment. |
| ENG-007 | Use small fixtures for NaN, infinity, flatlines, truncation and declared limits. |
| ENG-008 | Reject unknown keys, missing requested IDs, conflicting fields and collisions. |
| ENG-009 | Install the wheel in a clean environment and smoke-test imports and CLI. |
| ENG-010 | Inject conflicting duplicates, millivolt units, invalid scales and missing channels. |
| ENG-011 | Test missing MLII, absent secondary, reversed 114 and a non-360 Hz header. |
| DOC-001 | Generate claims from manifest counts and scan rendered labels. |
| DOC-002 | Render fold counts from the splitter and check an ictal window inside the guard. |
| DOC-003 | Match app, figures and model card labels against the publication. |
| DOC-004 | Compare text with all fold_weights and the decision log. |
| DOC-005 | Compare against a manual clipped log-probability logistic fit. |
| TEST-001 | Exercise true aliases, bootstrap unit counts and known class counts. |
| TEST-002 | Fail if the expected CNN test count is skipped in the DL job. |

## 8. Data leakage analysis

### Split and fit trace

1. `pipeline.py:168-198` loads all rows. It transforms stateless features before splitting, while stateful features receive a fresh factory. `features/base.py:7-24` defaults to stateless. Pure row transformations are safe under this ordering. ECG "stateless" context still pools rows of each record. This is safe across intact **record** partitions but would mix contexts under random row splits or accidental ID reuse.
2. `evaluation/_split.py:4-18` calls fit_transform on training rows and transform on evaluation rows. `evaluation/cv.py:25-63`, `oof.py:12-73` and `nested_cv.py:96-189` pass the matching group slices and check separation for grouped splits. Heart preprocessing and the outer CNN waveform normalization are fitted within each training fold. No across-fold fitted scaler, whole-table imputer, label column in Heart X, or cached learned transform was found. Assertions disappear under optimized Python. Grouped CV without groups falls back to ordinary stratification.
3. `pipeline.py:117-154` resolves named splits into record lists. `evaluation/holdout.py:22-56` compares string group IDs, rejects empty sides and shared literal IDs, and permits partial presence of a requested list. It cannot catch biological aliases. An explicit list can also leave rows unused. `datasets/mitbih.py:125-139` prioritizes explicit records over subset and paced filtering. Check completeness and uniqueness before fitting.
4. `models/calibrated.py:162-215` clones a base per grouped training split when supplied groups, aligns OOF columns, learns a calibrator, then refits or ensembles. `models/weighted.py:17-24` forwards the flag. The shipped calibrated ECG configs have no outer sklearn preprocessor. A temporary composition with standard_scaler lacked accepts_groups, so the top-level helper would silently omit groups. Heart configs do not combine this path with calibration.
5. The outer fit precedes the CNN's own validation split. `models/torch_cnn.py:192-208,231-233` fits auxiliary normalization and class weights on the internal training indices. Waveform normalization has already seen the internal validation covariates, and in calibrated CNNs the inner calibration covariates too. The default internal group split uses a suitable training-class fold when possible. A three-group, 36-row fixture shared all three groups after fallback. No such small-group condition was observed in the main shipped cohorts.
6. Stored HistGB reports automatic early stopping, a 0.1 validation fraction and 36 iterations. The installed sklearn fit source selects row validation above 10,000 rows. Replaying its stratified split with the stored random seed 1608637542 yielded 5,097 validation beats sharing all 22 records with training. The shared windows and templates can favor same-record stopping. This affects development independence, without giving the stopping procedure DS2 labels. The 4,037-window CHB benchmark is below the automatic trigger.

### ECG identity and affected claims

Record-disjoint means no recording ID is used on both sides. Subject-disjoint additionally keeps every recording from one person together. The intersection of DS1 and DS2 record sets is empty. Their canonical subject intersection contains the person behind 201 and 202. Counting the 22 DS2 people as clusters is internally consistent **within DS2**. It cannot justify a 22-new-patient estimand. DS1 by itself also has 22 distinct people. No direct fitting of DS2 rows by current DS1-only tuning was found.

| Path | Consequence |
|---|---|
| All ten `configs/ecg*` holdouts, `scripts/make_ecg_figures.py:74,124,146-164` | Plain and weighted RF, rich LR/RF/HistGB, calibrated HistGB, dual RF and single, dual and calibrated CNN tables or plots share the historical split. Four DS1-only CV configs avoid the alias internally. |
| `scripts/select_ecg_weights.py:94-124`, `scripts/tune_ecg_class_s.py:59-69,289-358` | Guards reject DS2 record names. The current DS1 pool does not include 202. A subject present in calibration/development is represented again during DS2 scoring. No evidence that calibration directly consumes DS2 records. |
| `scripts/eval_nested_bootstrap.py:332-366,374-499,591` | Record-name guard passes. All DS2 cluster and paired differences, naive comparisons and their figures describe a mixed seen/unseen cohort. DS1 nested RF remains internally separate. A pooled all-record CV or bootstrap would need canonical clusters. |
| `scripts/explain_models.py:116-175,190-206`, `docs/explain_summary.json:97,187` | ECG permutation and class S analyses contain 202. Their labels overstate unseen performance. |
| `README.md:17,76,102,119,142-153`, `docs/ECG.md:20-29,72,109,125-145`, `docs/LIMITATIONS.md:29-44` | Claims of complete independence and one untouched evaluation need revision. DS2 beats are distinct from training beats, including those from 202. |
| `docs/model_card_ecg.md:7-9,17,25-35,85-86,103-114,127-138,150-164`, `app/streamlit_app.py:204,219-224,248,261` | ECG is the affected identity card. The UI calls DS2 patients unseen and describes a record as a patient record. Its DS1-model caption is consistent with the training config. |

**Recommended architecture for Part 1, design only.** Keep immutable sample keys (dataset, record_id, R location or window start), a separately versioned canonical subject_id and the original split assignment. Store a manifest with raw digests, actual lead names, transformation version and exclusions. Resolve legacy DS1/DS2 by record, then validate subject sets. Preserve a clearly flagged historical comparison. A minimal strict sensitivity protocol keeps DS1 intact and excludes 202 from evaluation. Predeclare how to handle the pair before future comparisons. Use subjects for outer and inner splits, calibration, early stopping and clustered resampling. Use ordered record IDs for filters, RR, templates, residuals and context resets. Merging both recordings into one feature group would manufacture temporal adjacency and mix contexts. Export bundles with a training population digest. Check all consumers including app and figures.

### Development reuse and model selection

The stock nested engine rebuilds candidates inside outer training. The Stage B script takes a different path. In `tune_ecg_class_s.py:131-160`, the validation scores for fold K were generated by a base fit excluding K. However, the score rows used to train its calibrator and choose weights came from other folds whose base training sets include K. Replaying the same split plan confirmed dependency for **all** 38,646 / 40,124 / 41,980 / 41,810 / 41,316 meta-training rows respectively. This is a dependency check, without estimating the size or direction of bias. The full sigmoid curve also fits and scores the calibrator on the same OOF pairs (179-188,229-246). Treat it as developmental.

The script searches 13 S weights × 5 V weights, maximizing N/S/V macro-F1 with S F1 as tie-breaker (46-51,90-106). The Stage B nested table in docs/ECG.md:113-123 associates fixed settings with a fold-varying rule. For example, the single CNN sigmoid S weights in JSON are 6, 4, 3, 4, 6. The deployed calibration config uses three internal folds and an ensemble for the single CNN. The DS1 analysis used five-fold base OOF scores. These are different procedures. Earlier weight selection maximizes pooled DS1 OOF performance, so its best development score includes search optimism. The historical claim of prior DS2 influence appears in docs/ECG.md:58-62 and conflicts with docs/ecg_weights_ds1.json:41. The chronology cannot be independently reconstructed from fitted artifacts. Repeated reporting is evident. Undocumented direct tuning of every model on DS2 is unproven.

### CHB-MIT evaluation and limits

`datasets/chbmit.py:278-332` lays down 4 s windows at file start, without overlap. A window is positive if its maximum overlap with any single event reaches 2 s. This rule takes precedence over the ±10 s guard. Other windows touching guard interiors are omitted. Of 17,342 complete windows, 367 qualify as positive, 115 are excluded and 16,860 are eligible negatives. Per-file evenly spaced selection retains only 3,670 negatives. With no positives the default cap is still 100 negatives per file. The selected rate 367/4,037 = 9.09% contrasts with 367/17,342 = 2.12% among full windows of these already selected files. Neither rate estimates population prevalence. Disabling subsampling alone leaves guards and missing timestamps.

`scripts/eval_chbmit.py:34-74,89-136,185-265` implements grouped five-fold OOF, row-random leakage controls, RF/HistGB LeaveOneGroupOut and RF validation importance. The actual held-out groups for seed 42 were {08}, {01,05}, {02,11,18}, {19,20}, {03,22}. All ten appear once. Models use estimator decisions without learned alarm thresholds or explicit CHB probability calibration. A fold-to-pooled AUC drop is consistent with differences in case mix or score scale. It does not identify miscalibration by itself. Evaluate calibration on natural, disjoint validation exposure with reliability curves, Brier score and calibration slope before fixing an alarm rule.

| Independently repeated RF LOPO | Positive / negative windows | TP / FN / FP / TN | Recall | F1 | AUC | Median positive score |
|---|---|---|---:|---:|---:|---:|
| chb18 | 21 / 210 | 1 / 20 / 0 / 210 | 0.0476 | 0.0909 | 0.7862 | 0.1367 |
| chb22 | 32 / 320 | 31 / 1 / 4 / 316 | 0.9688 | 0.9254 | 0.9984 | 0.7917 |

Each patient contributes only two seizures, totaling 80 s and 132 s respectively. Both have 28 raw signals and the requested 18-channel montage. **Unverified hypotheses** include differences in focal spread or signal amplitude, artifacts, sleep state, background spectra, duration and boundary mixtures, or score shift relative to the default decision threshold. A channel-count explanation alone is unsupported. Compare held-out score distributions by event, inspect blinded signal quality and channel-specific changes, match duration and state, repeat over more recordings and tune thresholds only on other patients. Never choose a threshold using these patients' LOPO errors.

**Continuous evaluation is unavailable for all six requested endpoints.** The current return type discards file identity, retained indices, coverage and event links. Even a low window FPR cannot be scaled into alarms per hour. A future design needs the following.

| Endpoint | Required evidence |
|---|---|
| Event sensitivity and missed events | Versioned subject, case, session, EDF and event IDs, annotated onset/offset, eligibility, event clustering, matching tolerances and one-to-one alarm assignment with unmatched events retained |
| False alarms per hour and per 24 h | Complete eligible monitoring intervals including seizure-free files, valid time masks, dropouts, gaps, seizure/postictal exclusion policy, merged unmatched alarm counts and a declared exposure denominator |
| Latency | Absolute or session-relative sampling clocks, file offsets, window start/end, score availability, detector delay, alarm issue time and missed-event handling |
| Time in warning | Ordered score series, frozen calibration and threshold, causal smoothing, hysteresis, minimum duration, refractory and reset rules, alarm start/end and union of warning intervals intersected with eligible time |

Preserve chronology across verified adjacent files and explicitly break state at gaps. Report per-subject exposure and event counts. Evaluate both patient-average and pooled results with subject uncertainty. No alarms were synthesized here.

## 9. Temporal causality analysis

Availability below is relative to the decision being issued. A transform can use only a completed window yet still inherit future samples from upstream processing. Fixed window length bounds the acquisition delay only. Compute, buffering and detector delays were not timed.

| Component and source under `src/biomed/` | Availability in isolation | Implication |
|---|---|---|
| `features/raw.py:16-17`, fixed training transforms, EDF gain conversion `datasets/chbmit.py:150-167` | Strictly causal given current input and fixed parameters | No future samples needed by these operations. The reader itself loads entire EDFs. |
| `datasets/eeg_bonn.py:76-91`, `features/stats_features.py:15-30`, `band_power.py:31-41`, `eeg_complexity.py:37-112` | Known 178-sample acquisition delay | Means, zero crossings, skew, kurtosis, line length, Welch powers, Hjorth, entropy, spectral edge, fractal and subwindow statistics use the completed excerpt window. No neighboring window smoothing found. Original excerpt selection was retrospective. |
| `datasets/mitbih.py:44-46,141-175` | Offline, complete recording | Third-order Butterworth 0.5–40 Hz plus filtfilt uses future samples. A beat spans R−90 through R+109 inclusive, so raw morphology alone waits about 0.30 s after R. Reference peaks are provided by annotations. |
| `features/ecg_beat.py:32-78` | Mixed | Previous RR is available at the current detected peak. Post-R shape needs the completed beat. Next RR and ratio require the next peak, a variable delay. Relative RR uses the entire record median. Beat median centering uses the whole beat. |
| `features/ecg_rich.py:205-273` | Offline plus complete-record normalization | Previous RR step can use past context. Relative references use all previous-RR values in the group. Centered 11-beat median and mean can use five later rows. Smoothing squared deviations from centered means can reach ten later rows. next2 uses the following row's next RR. Durations vary with rhythm. |
| `features/ecg_rich.py:113-202,309-326,366-404` | Complete recording for rich and dual representations | P, QRS and ST-T comparisons, normalized energy and amplitude, template residuals and cross-lead residual correlation use all beats per record. Same-beat inter-lead correlations alone could run at beat completion. |
| `features/signal.py:50-105`, `combined.py:46-74` | Frozen fold normalization is causal per value. Sample centering/scaling needs a window. Group residual needs complete context. | Single/dual ECG CNN configurations use median-centered waveforms, record residuals and 15 rhythm variables. Combining them inherits the longest dependency. |
| `datasets/chbmit.py:258-276` | Offline, complete recording in code | sosfiltfilt precedes resampling. At 256→128 Hz the actual operation after filtering is stride two. The alternative [resample_poly](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html) uses centered FIR processing and would need explicit delay and state. Frequency rounding and antialias protection need verification for other rates. |
| `features/eeg_multichannel.py:58-158` | Known four-second acquisition delay for already conditioned input | Twelve per-channel measures aggregated by mean, SD, q90 and max plus four spatial measures. No across-window state. Current upstream signal remains offline. |
| `models/torch_cnn.py:83-124,306-332` | Completed input window | Symmetric padding, convolutions and global average pooling use the supplied window. No per-time-step causal output. EEG and ECG inherit upstream dependencies. |
| `app/streamlit_app.py:115-125,187-189,219-224` | Complete submitted batch or selected local record | EEG averages all submitted windows. ECG depends on supplied RR and all beats in its group. No deployed continuous alarm smoothing or state machine was identified. |

A synthetic future pulse changed pre-onset values by up to 0.3464 on the ECG filter and 0.1049 on the CHB path in unit-input experiments. For the first DS2 beat, 27 of 90 rich features changed when scored alone versus full context, and 24 changed using a 100-beat prefix. Multiplying the record's next-RR column by 1.3 changed seven features of that beat. These probes show dependence, without estimating clinical effect.

The ECG card at lines 158-164 already warns of offline operation. CHB uses the term causal in `features/eeg_multichannel.py:1,40`, docs/model_card_chbmit.md:57-79 and docs/CHBMIT.md:54,66,115. Window-local computation is compatible with issuing a score at its end given causal inputs. The end-to-end implementation is future-dependent. No validated real-time claim or implementation was found.

For a separate streaming experiment, specify prediction deadlines and label alignment, use one-sided filtering and stateful decimation, bound the buffer, replace centered smoothers and full-record statistics with past-only updates, document cold start, and use detected R peaks with explicitly delayed morphology or a pre-R endpoint. Refit and recalibrate each changed input contract. Validate prefix invariance, chunk equivalence, reset behavior and end-to-end latency including smoothing.

## 10. Statistical validity analysis

**Split estimands.** StratifiedGroupKFold preserves provided IDs while seeking class balance. It does not guarantee equal subjects per fold. LOPO uses one held-out group at a time. Fold summaries are unweighted means with sample SD over folds or repeated folds (`pipeline.py:204-217`). Fold SD is descriptive because training sets overlap. Undefined AUC in a single-class fold needs explicit handling, as pandas means can skip NaNs. The LOPO script uses None for unsupported AUC but zero for unsupported recall, precision or FPR. This matters when adding seizure-free subjects.

**Aggregation changes the answer.** For CHB LR the same OOF decisions give 0.4116 mean fold F1, 0.3571 pooled F1 and 0.4441 equal-patient mean F1. ROC-AUC is 0.8090 by fold and 0.7738 pooled. Pooled ranking compares scores from different fits. AP is 0.4531 using average_precision_score, a step-weighted precision-recall summary. Figures labeled PR-AUC should identify this convention. The LOPO table averages rounded patient scores, targeting another training size. Comparing a randomly split leakage control with patient folds illustrates sensitivity to design. The difference does not isolate a causal memorization effect.

**Selection.** `evaluation/nested_cv.py:97-174` generates shuffled outer folds, fixed candidate splits within each outer training pool, seed +100 + fold for inner splits, highest mean inner score, and refit on all outer training rows. Ties favor the first candidate. The inner minus outer score gap also reflects fold difficulty and training size. Heart LR chose C=0.05 in each of five folds from six candidates. The RF comparison in scripts/eval_nested_bootstrap.py:108-125 also changes tree count from 300 to 150, so its contrast combines tuning and model size. Standard nested CV here is distinct from SCI-002. Notebook 04 explores thresholds on OOF results. Any reported optimum needs independent evaluation.

**Metrics and decisions.** `evaluation/metrics.py:17-43` computes binary F1 for class 1 or per-class precision, recall and F1 with undefined ratios set to zero. Macro-F1 is the arithmetic mean of the configured class F1s. Full confusion counts include F mistakes even when F1-F is omitted. DS1 has 414 F beats, 372 from 208. The choice limits interpretation to N/S/V. `ecg_rf.yaml:18`, `ecg_cnn_dual.yaml:29`, `ecg_cnn_calibrated.yaml:31` and `ecg_hist_gb_rich_calibrated.yaml:20` set F weight to zero. Weighted argmax does not change predict_proba. A class F decision is suppressed under these configurations. The tested unweighted HistGB still predicts F. Accuracy alone hides S recall of 0.1688.

**Calibration.** `models/calibrated.py:13-79,102-160,191-237` clips probabilities, fits temperature by bounded log-loss minimization, sigmoid per class on log probabilities or isotonic per class, then renormalizes. ECE uses ten bins by default for top-label or class-specific probabilities. Multiclass Brier sums squared class deviations before averaging. ECE assumes index-coded labels. The Stage B plot's full sigmoid results are in-sample at calibration level. A low aggregate ECE can coexist with poor rare-class performance. ECE of a probability vector and performance of a weighted action rule are separate quantities. No calibrated clinical risk claim is supported.

**Uncertainty checks.** `evaluation/bootstrap.py:128-146,248-314,368-449` samples groups with replacement via multiplicity matrices and pooled confusion totals or weighted AUC. Row draws use multinomial counts when possible. Paired comparisons share draws or sample joint confusion cells, using B minus A. Percentile intervals are conditional on fixed predictions. CHB clusters are subjects in the local cohort, Bonn clusters are excerpts, ECG DS2 clusters are records with a one-to-one mapping inside DS2, Heart rows are assumed independent. Model fitting, preprocessing refits, chosen thresholds and cohort selection are outside these intervals. A cluster bootstrap on OOF predictions also does not model dependence from shared training sets.

* A direct 200-draw three-cluster expansion matched the implementation's F1 and paired F1 interval bounds and sample standard errors. All 200 F1 draws were retained but only 188 had both classes for AUC. A fixed-label absent class can contribute zero F1. Report valid draws per endpoint and define what is estimable in advance.
* Repeated 2,000-draw seed-42 clustered calculations exactly matched stored HistGB DS2 macro-F1 95% CI [0.6442, 0.7962], S F1 [0.0455, 0.4483] and CHB LR pooled AUC [0.6628, 0.9093]. The limited number of groups and influential cases warrant leave-one-cluster sensitivity.
* Paired Heart LR OOF AUC difference +0.008028 [0.000438, 0.015587] and nominal p=0.036982 reproduced. The implemented p is twice the smaller tail count including ties, plus one inside the numerator adjustment, divided by B+1 and capped at one. This describes the bootstrap sign distribution. It is not a generally exact null randomization test. No family-wise adjustment was found for the many models and outcomes. README.md:142-158 and docs/LIMITATIONS.md:63-78 should present exploratory evidence. A CI spanning zero alone cannot prove inadequate sample size or equivalence. Predefine primary comparisons and control multiplicity, for example with Holm adjustment for a prespecified family.
* `explain.py:83-114,166-202` passes held-out tabular rows to sklearn permutation importance. Grouping controls the folds but not the permutations. Fold variation and repeat variation differ. Correlated features can substitute for each other. Consider within-record, temporal-block or grouped-feature permutations and report uncertainty across patients. No feature attribution establishes causality.

## 11. Engineering findings

**Strengths.** Dataset and feature contracts, model factories, explicit targets, separate evaluation/export paths, nested builders, synthetic WFDB/EDF tests and cached raw representations support local experiments. Seeded splits and most model defaults are deterministic in the audited environment. Bundle and config hashes are captured in JSON.

**Configuration and provenance.** YAML uses safe_load and registry errors, without a complete schema linking task, label vocabulary, preprocessing, shape, lead, rate and evaluation. Multiple scripts reconstruct loops and fixed hyperparameters independently of YAML. `scripts/make_ecg_figures.py:136-143` reuses summaries by experiment name without comparing configurations. `pipeline.py:219-257` omits resolved defaults, complete calibration settings, IDs, fold membership, raw and code hashes, runtime and environment. Historical n_samples can refer to the full input rather than test support. `compare.py` may silently omit invalid files or rank unlike cohorts. Use explicit protocol IDs and immutable outputs.

**API and maintenance.** Most cross-module arrays, configs and return types lack annotations. A single groups vector carries several meanings. Stateful n_features counts default names before fitting. The dual ECG CNN actually has four channels plus 15 auxiliary values. A weighted mock with classes [0,2] returned [0.25,0,0.75,0] while exposing only two classes. `evaluation/oof.py:69-72` and `nested_cv.py:27-32` index compact columns and would lose the 0.75. No evidence that this changed the reproduced benchmarks. SignalBatch[-1] returned zero rows. The SVM, standalone standard_scaler preprocessor and isotonic mode have no shipped config. Optional TreeSHAP is dormant in this environment. No wholesale module was proven unreachable. `scripts/make_figures.py:20-64` runs work at import and duplicates label and prediction logic. Prefer shared evaluators and import-safe CLIs.

**Storage, integrity and portability.** ECG uses v2 parameter metadata and a shortened hash, without data fingerprints. CHB v1 includes filenames, sizes and nanosecond mtimes (`datasets/chbmit.py:334-366,394-403`). Same-size content changes with preserved time can escape detection and copying can trigger needless misses. Both direct NPZ writes lack locking and atomic replacement. `scripts/download_chbmit.py:33-65` uses partial-file replacement but size checks can accept a nonempty file when remote size is unknown. Use official hashes and provenance checks. Defaults derive data roots from source paths while outputs and bundles use current working directory. Wheel installs, non-root execution and read-only installs may differ. Test Windows paths, UTF-8 output, locked files and concurrent processes. Existing root tools and notebooks assume a checkout. Avoid overwriting results on repeated runs. No new dependency was installed.

**Numerics.** Constant input yielded two nonfinite stats (skew and kurtosis), despite finite raw values. ECG morphology has similar moment calculations (`ecg_beat.py:74-76`). Many ratios have epsilon guards but tiny template range can yield extreme values. ECG direct-form bandpass requires stability checks for other cutoffs. Validate flatlines, missing leads, extreme amplitudes, low sampling rates, antialiasing and Welch resolution. The default Bonn 128-sample Welch grid has approximately 1.36 Hz spacing. Hard band boundaries and short epochs limit low-frequency interpretation.

**App and model trust.** Streamlit caches bundles by path and local data separately. Local ECG uses the full selected record for context. Uploads read whole UTF-8 TXT/CSV files, parse floats and allow 200 waveform values plus supplied or default 800 ms RR values, or 202 columns including RR in samples. No raw ECG filtering, R detection, timing or record provenance checks occur on upload. Labels and probabilities trigger duplicate feature extraction. EEG silently drops trailing samples and uses an unvalidated mean-score threshold. The EEG parser accepts NaN while the ECG parser checks finite values and positive RR. Add resource bounds, input validation, clear units, consent and retention rules before public deployment. The app already warns that it is educational. No upload-to-joblib path or explicit external upload forwarding was found. Joblib loading is for fixed local artifacts and requires [trusted, verified model files](https://scikit-learn.org/stable/model_persistence.html). Add digest checks, versions, preprocessing identity and cache invalidation when a file changes. No deployed-server penetration testing was performed.

## 12. Benchmark reproducibility

Same installed versions and shipped YAML, seed 42. Four experiments used run_experiment with an isolated output root. CHB and ECG used uncached reads. For ECG, the stored feature extractor transformed ordered rows grouped by record. The stored classifier predicted DS2 once. An independent estimator from the YAML fitted DS1 only and agreed on every DS2 decision. Direct confusion-matrix F1 and accuracy matched the metric function. The audit never called the production export CLI.

| Task | Historical accuracy / F1 / AUC | Reproduced accuracy / F1 / AUC | Status | Seconds |
|---|---|---|---|---:|
| Heart LR | .8415 / .8206 / .9139 | .8415 / .8206 / .9139 | Reproduced | 0.30 |
| Heart LR nested 5×3 | .8547 / .8364 / .9201 | .8547 / .8364 / .9201 | Reproduced | 4.32 |
| Bonn RF | .9748 / .9376 / .9951 | .9748 / .9376 / .9951 | Reproduced | 12.71 |
| ECG HistGB DS2 | .9370 / .7031 / — | .9370 / .7031 / — | Reproduced | 33.52 |
| CHB LR | .7854 / .4116 / .8090 | .7854 / .4116 / .8090 | Reproduced | 21.80 |

ECG F1 is the N/S/V macro average, without an AUC endpoint. Other rows are fold means for binary tasks. Times include audit-specific work and may overlap pytest. Every saved summary metric matched at four decimals. All four CV fold tables matched historical CSVs exactly after parsing. README.md:27,64,82,96,156 and the EEG, CHB, ECG and Heart cards at lines 93, 99, 111 and 59/71 respectively agree on their displayed metrics. The nested Heart README highlights AUC only. docs/nested_bootstrap_summary.json uses 2,000 draws whereas the YAML uses 1,000. Nested Heart OOF AUC is 0.9170, with [0.8830,0.9458] at 2,000 and [0.8826,0.9451] at 1,000. Both are consistent with their own protocols. No separate standard full-Bonn RF JSON in docs was required. Full CNNs, complete RF LOPO, other historical variants and SHAP were **not executed**. Longitudinal and external performance are **unable to verify**.

### Fixed-model sensitivity

| Evaluation | Beats | Accuracy | Macro-F1 N/S/V | S F1 | S recall | F F1 | Macro-F1 all four |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical DS2 | 49,661 | 0.937013 | 0.703106 | 0.187879 | 0.168845 | 0.510972 | 0.655072 |
| Same predictions excluding 202 | 47,527 | 0.937488 | 0.698738 | 0.173519 | 0.150477 | 0.534653 | 0.657717 |
| Difference | −2,134 | +0.000475 | −0.004367 | −0.014360 | −0.018368 | +0.023682 | +0.002645 |

Record 202 supplies 42 of the 310 correctly detected S beats, from 55 true S beats in that record. Removing it changes class composition, errors and denominators. Even the direction of the macro change depends on whether F is averaged. This comparison does not estimate what the model would have learned without record 201. No reallocation or test-driven choice of protocol was made.

### Reproduction notes

Use the baseline commit, pinned dependencies and verified data for this historical comparison. Write all results to a separate directory.

1. From the checkout root and pinned environment, use the test options in section 6 with unique destinations. Redirect explicit bytecode compilation via PYTHONPYCACHEPREFIX on future audits.
2. Load each YAML with pipeline.load_config. In memory only, use a unique output_dir and disable use_cache in CHB and ECG dataset params. Run pipeline.run_experiment for the four CV tasks. Compare parsed folds and all summary keys against the named experiments in JSON.
3. For HistGB use the DS1-specific bundle and ordered beat arrays. Set F to bundle features transformed with record IDs. Select rows whose IDs belong to DS2. Predict once, then restrict labels and predictions with the same record != 202 mask. Use labels 0,1,2,3 and macro_labels 0,1,2. Refit the balanced seed-42 YAML classifier on F restricted to DS1 to check equivalence. Keep the primary bundle fixed.
4. For OOF checks retain class-1 probabilities from the matching folds and recompute pooled metrics, group means and seed-42 percentile bounds. For RF LOPO exclude the entire selected patient, fit the 300-tree RF on the remaining nine and apply predict to every retained test window.

## 13. Hardware and scalability assessment

The five measured tasks and synthetic CNN tests ran on CPU. The 909 MB raw subset accounts for about 2% of the [42.6 GB uncompressed CHB release](https://physionet.org/content/chbmit/1.0.0/).

| Planning quantity | Estimate and assumptions |
|---|---|
| Dense EEG waveform cost | 18 × 128 × 3,600 × 4 bytes = 31.64 MiB per hour float32, doubled for float64. A **scenario** of 1,000 hours produces 900,000 windows, about 30.9 GiB float32 and 61.8 GiB float64. This is not a measured total monitoring time. |
| Peak memory | Concatenation duplicates arrays. Keeping both the float32 tensor and float64 conversion alone needs about 92.7 GiB for that scenario, before temporary FFTs and split copies. CNN validation is passed in one device call (torch_cnn.py:264-289). Budget additional memory for runtime overhead. |
| Bounded alternative | A 52-feature float32 matrix for 900,000 rows takes about 179 MiB plus indices and metadata. Start with one sequential worker and small time blocks, profile peaks and limit native thread pools. A 16 GiB system should suffice for bounded extraction and compact models if enough free RAM is reserved. 32 GiB gives extra headroom. |
| Disk | Plan 60–80 GB free for raw EDF plus compact feature workflows and temporary files, or 100–150 GB if also retaining dense waveform shards, checksums and multiple runs. Avoid a simultaneous full archive and extracted copy. |
| CPU and GPU | At 21.8 s for 19.27 h of selected-file CHB LR, a simple file-time scaling gives about 19 minutes per 1,000 h under the **same thinning and throughput**. Dense features, long files, I/O, LOPO and repeats can cost substantially more. Budget a pilot before committing hours or days. Classical work requires no GPU. Repeated CNN CV may be CPU-bound. An 8–12 GiB CUDA device is a planning target for minibatched experiments, not a measured minimum. |

Size the cohort manifest before expanding. A full benchmark requires bounded reads, incremental transforms, file-indexed arrays and validation batching. Increasing RAM alone does not address missing annotation status or data selection.

## 14. Prioritized recommendations

1. Separate subject, recording and time keys, lock the ECG protocol, and require explicit training membership for export. Preserve the historical comparison under a distinct scope.
2. Rebuild Stage B as genuinely nested model selection and isolate early stopping, normalization and calibration. Freeze the F policy and primary estimands before retesting.
3. Secure sufficient storage and a checked CHB manifest. Resolve alias, annotation and montage exceptions before including new cases. Keep complete test timelines and real background.
4. Specify event matching, exposure, causal filters, decision times and streaming replay tests before evaluating alarm behavior.
5. Predeclare statistical comparisons, add retraining variability and external validation, and make outputs, model cards, app labels and CI traceable to the same manifests.

## 15. Proposed research roadmap

Follow the [13-part tracker](../../IMPLEMENTATION_PROGRESS.md). Parts 1–3 establish independent identities, monitoring coverage and event definitions. Part 4 defines temporally available inputs. Parts 5–7 address generalization, uncertainty and external validation. Parts 8–12 harden reproducibility and the application, regenerate scientific claims and establish a manuscript and release evidence trail. Basic provenance checks should accompany each experiment as it is introduced. Part 0 ended with this audit.

## 16. Open scientific questions

* Which ECG decision time is relevant, and what degradation follows detected peaks, removal of future RR, and replacement of full-record adaptation?
* Should the primary new-person ECG endpoint retain F, define a documented abstention policy or treat N/S/V as a prespecified secondary target? Is there independent F support beyond record 208?
* How much CHB variation remains after controlling for morphology, event duration, background exposure and recording quality? Which patient groups drive pooled ranking differences?
* What latency, warning burden and false alarm exposure would make a useful event endpoint? Which intervals are observable and who adjudicates unknown annotations?
* Can the Bonn conversion history and filtering be verified? Which Heart predictors exist at the intended decision time? Which external cohorts offer compatible labels and an independent test?
* Which improvements survive repeated subject-level fitting, multiplicity control and an untouched external evaluation?
