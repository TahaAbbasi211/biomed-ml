# Implementation progress

**Baseline date** 2026-12-18 · **Branch** research/patient-generalization-v2 · **Commit** 3e2db30451cca589c8b60b469d60f4cf719824f7

[Research audit](docs/audit/RESEARCH_AUDIT.md) · [Baseline and issue index](docs/audit/baseline_summary.json)

Parts 0 through 7 cover the initial audit through the reviewed external pilot. Part 8 has local implementation and verification evidence. Parts 9–12 remain proposed work. Dependencies and resource estimates are planning assumptions. Every stage should retain protocol and dataset versions alongside its results. A historical score is a comparator, never an acceptance target.

## Part 0 — Scientific and engineering audit

**Status** — Completed

- **Objectives** — Establish a read-only scientific baseline, quantify overlap, validate metrics and locate engineering weaknesses.
- **Dependencies** — Existing checkout and installed Python environment.
- **Identified issues** — 37 entries in the linked register, including SCI-001, SCI-002, SCI-003, STAT-005 and ENG-001.
- **Required datasets** — Local Bonn, MIT-BIH, CHB-MIT subset and Cleveland, plus public metadata.
- **Compute** — CPU only. Instrumented tests took 245.60 s. No benchmark CNN retraining.
- **Acceptance** — Test results and coverage captured, five lightweight benchmarks checked, fixed-model sensitivity measured, issue evidence and remaining limits recorded. Source, configurations, datasets, bundles and historical results preserved. The explicit compile test refreshed ignored app bytecode.

## Part 1 — MIT-BIH patient overlap correction

**Status** — Classical comparisons published. Integrity corrections under local review.

- **Objectives** — Separate subject identity, record context and sample position. Define a strict primary protocol and label the historical split. Enforce fit scope throughout export and evaluation.
- **Dependencies** — Part 0, explicit policy for the 201/202 pair and prospective decisions on metrics and class F.
- **Identified issues** — SCI-001, SCI-002, SCI-008, SCI-011, STAT-005, STAT-006, ENG-001, DOC-001, TEST-001.
- **Required datasets** — 48 verified local WFDB triples and documented identity exceptions.
- **Compute** — CPU, 8–16 GiB, minutes for classical checks. Full CNN comparisons require separate timing.
- **Acceptance** — Strict mode rejects intersecting subject sets in all folds and calibration steps. Legacy mode exposes one shared subject. Record-level features stay isolated. Group manifests, actual training membership, decision rules, uncertainty units and updated comparisons are reviewable.

### Part 1A — Identity architecture and leakage prevention

**Status** — Completed on 2026-12-18, pending user review

- **Objectives and issues** — Address SCI-001 and ENG-001, correct the ECG claims in DOC-001 and add regression coverage for TEST-001.
- **Dependencies and data** — Part 0, the PhysioNet identity exception, local MIT-BIH WFDB files and the existing Python environment. No downloads or CNN benchmark training.
- **Architecture** — Immutable per-column sample metadata preserves record and annotation position. Records 201 and 202 map to `mitbih_201_202`. Grouped splitters, supported model fit interfaces and bootstrap receive subjects. Signal processing and templates receive records. Cache v3 stores positions. Legacy caches remain intact. Export restricts the fit to DS1 and records provenance.
- **Acceptance** — Reject invalid strict partitions before fitting. Preserve historical DS1 and DS2, expose the shared subject and verify parity of all ten strict YAMLs. Match retained features and labels after a single DS1 model fit. Keep held-out records out of learned preprocessing and export.
- **Compute and measured results** — CPU only, three-thread bound, 26.006 s for the paired HistGB comparison. DS1 had 50,969 beats from 22 subjects. Conventional DS2 had 49,661 beats from 22 subjects, one shared. DS2_STRICT had 47,527 beats from 21 unseen subjects. N/S/V macro-F1 was 0.703106 and 0.698738 respectively. Every retained feature row matched across 90 columns and every retained prediction agreed. Both confusion matrices matched Part 0. See [protocol details](docs/ECG_STRICT.md) and [measured JSON](docs/ecg_strict_summary.json).
- **Tests** — The Part 0 baseline was 125 passing tests including four PyTorch tests. The initial Part 1A run passed 166 tests before the final guard and model-interface checks. Final `python -m pytest -q -rs` passed 169 tests in 169.29 s, including 44 new cases, the real MIT-BIH population check and all four existing PyTorch tests. No failures or skips. One Dash plugin deprecation warning. The fit probes confirmed that feature fitting and scaling excluded DS2. All ten strict configurations matched their conventional counterparts apart from the protocol, test set, experiment name and output directory.
- **Verification** — Ran `python scripts/eval_ecg_strict.py --models hist_gb --seed 42`. The output under `outputs/part1a/` and published JSON agree byte for byte. SHA-256 checks matched all 1,057 files in the pre-run preservation manifest. Git whitespace checks passed. No model export, commit or push.
- **Files** — Updated `src/biomed/{data,pipeline,train}.py`, `datasets/mitbih.py`, `features/ecg_rich.py` terminology and `evaluation/{_split,cv,holdout,metrics,nested_cv,oof}.py`. Added `evaluation/mitbih.py`, `configs/ecg_*_strict.yaml`, `scripts/eval_ecg_strict.py`, the two linked documents and `tests/test_{subject_identity,mitbih_protocols,group_routing,training_safety,ecg_strict_evaluation}.py`. Updated `scripts/{eval_nested_bootstrap,explain_models,make_ecg_figures,select_ecg_weights,tune_ecg_class_s}.py`, Streamlit labels, README, ECG guide, model card, limitations and this roadmap.
- **Limits** — The test population changed. The score difference cannot isolate causal bias. Prior DS2 exposure influenced class F weight design. The strict test remains internal, preprocessing remains offline and legacy bundle membership remains unverified.

### Part 1B — Calibration and model selection integrity

**Status** — Reviewed and published with Part 1B.1 at `028d81811418a71992c705760a422c4b5df3e45d`.

- **Dependencies and objective** — Build on Part 1A identities at `14e16faee660f1e7fdbeae873fdcf9fa069c5526`. Isolate every learned operation, preserve record-local features and compare fixed calibration policies within DS1.
- **Evidence** — [Protocol, results and commands](docs/ECG_CALIBRATION.md) · [Aggregate JSON](docs/ecg_calibration_nested_summary.json). Local beat-level evidence stays under `outputs/part1b/`.

| Finding | Status | Root cause, decision and verification |
|---|---|---|
| SCI-002 | FIXED | Re-splitting global OOF scores leaked outer subjects through base fits in 5/5 folds. Fresh three-fold inner predictions within each grouped outer fold gave complete coverage and zero overlap in 45 inner fits and 15 outer refits across the three models. Fixed-split label perturbations preserved learned parameters and predicted probabilities. |
| SCI-008 | FIXED | Automatic HistGB row stopping shared 22 subjects. Historical configs remain available. Research fits explicitly disable it. The fixed comparison used 25 iterations. Separate staged selection and refit are recorded below. |
| SCI-010 | FIXED | Small CNN cohorts previously fell back to sample splitting. The three-subject fixture went from three shared subjects to zero. Group holdouts preserve training classes. Infeasible validation disables explicitly or raises. CPU tests check per-clone normalization and deterministic replay. |
| SCI-011 | FIXED | The outer Pipeline hid group support. The adapter routes training IDs to supported final steps. The factory clones preprocessing within calibration. Spies verify rows, subjects and statistics. Unsupported stateful compositions fail explicitly. |
| ENG-005 | FIXED | A weighted estimator advertised observed labels for padded columns. Explicit label alignment restored class 2 from 0 to 0.5 and row sums from 0.5 to 1 in the balanced missing-class control. Clone, pipeline, serialization, inference and bootstrap tests cover ordering. |
| STAT-005 | DOCUMENTED LIMITATION | Past DS2 exposure influenced F suppression. The archived rationale is corrected alongside the historical files. Both positive-F and historical F=0 policies now use DS1-only joint training. Earlier exposure is irreversible. |

**Verification.** Before implementation, 169 tests passed in 372.22 s. Two focused runs passed 38 and 36 cases. An intermediate full suite passed 238 in 221.95 s. The final suite passed 240 in 181.16 s, with no failures or skips and one pre-existing Dash plugin deprecation warning. The 71 new cases comprise 31 probability, 19 CNN and 21 calibration/selection tests. All four prior optional PyTorch tests ran. All 26 ECG configurations constructed and cloned, and both legacy bundles produced valid synthetic probabilities. The before/after timings have different thread and bytecode settings and do not establish a speedup.

**Experiments.** A parallel forest smoke run showed rounding-level replay differences. A slower three-thread attempt was stopped before it finished a full model. Neither supplied reported scores. Single-thread synthetic replay passed in 4.80 s. Complete 5 × 3 DS1 calibration took 863.94 s for 50,969 beats from 22 subjects (peak process working set 479.4 MiB). Raw vs sigmoid vs sigmoid with tuned positive-F N/S/V macro-F1 was 0.7443 / 0.6600 / 0.7179 for HistGB, 0.5820 / 0.5695 / 0.5840 for logistic regression and 0.7253 / 0.6589 / 0.7477 for forest. Sigmoid reduced Brier in all three but the positive-F tuned rules found no true F beats. No DS2 selection or new holdout scoring was performed.

**Iteration selection.** Three grouped folds compared 25, 50, 75, 100 and 150 iterations with early stopping off. The highest mean training-selection objective was 0.783252 at 75. All 22 subjects entered the 75-iteration refit (173.36 s total, 460.7 MiB peak process working set). This study produced no independent performance estimate.

**Preservation.** The 906-file SHA-256 manifest differed only for the three intentionally updated ECG, limitations and model-card documents. All listed datasets, caches, bundles, private audit references, historical results and Part 1A artifacts matched. The exported PNGs matched the inspected local renders byte for byte. Public JSON contains aggregate results only. Git whitespace and documentation link checks passed. No staging, commit or push.

**Files added.** `configs/research_ecg_hist_gb_{ds1_cv,nested}.yaml`, `src/biomed/evaluation/{calibration_cv,probabilities}.py`, `scripts/{eval_ecg_calibration_nested,eval_ecg_iterations,plot_ecg_calibration_nested}.py`, `tests/test_{calibration_integrity,cnn_validation,probability_contract}.py`, `docs/ECG_CALIBRATION.md`, `docs/ecg_calibration_nested_summary.json` and `docs/ecg_nested_{reliability,class_s_pr,calibration_comparison}.png`.

**Files modified.** `src/biomed/{pipeline,inference,explain}.py`, `src/biomed/evaluation/{_split,bootstrap,cv,holdout,metrics,nested_cv,oof}.py`, `src/biomed/models/{weighted,calibrated,torch_cnn}.py`, `scripts/{eval_chbmit,eval_nested_bootstrap,make_ecg_figures,select_ecg_weights,tune_ecg_class_s}.py`, `README.md`, `docs/{ECG,model_card_ecg,LIMITATIONS}.md` and this roadmap. Shared callers changed only to preserve the fit and probability contracts.

**DEFERRED.** Full nested iteration-grid benchmarking, large CNN training, cohort comparisons and statistical inference remain outside this run. The data are offline and internally validated. Before Part 1C, review decision objectives, class F support, candidate lock, patient-level estimands and multiplicity. No model or policy has been selected using DS2 in this stage.

#### Part 1B.1 — Independent review corrections

**Status** — Corrected and published on 2026-12-19. The Part 1B review archive matched the 38 working files before edits. The [publication workflow](https://github.com/TahaAbbasi211/biomed-ml/actions/runs/50417372592) passed.

| Review finding | Status | Reproduction and correction |
|---|---|---|
| ECE column identity | FIXED | Perfect predictions for [0, 2] scored 0.5. Mapping columns through explicit labels gives 0.0. The optional class index still identifies a column. Invalid targets, vocabularies and bins are rejected. |
| Isotonic zero mass | FIXED | Masking after normalization left no mass and produced a division warning. Mask first, then use restricted raw probabilities or uniform observed-class mass when necessary. The reported case returns [1/3, 1/3, 1/3, 0] without warnings. |
| Unsupported weighted decisions | FIXED | F-only probability with F suppressed previously predicted N. The shared decision helper now raises a descriptive ValueError. The mixed grid records excluded candidates. A fixed unsupported policy fails without discarding beats. Stage B already delegates to the shared selection function. |
| Iteration metadata | FIXED | Direct logistic regression exposed an ndarray in both nested reports. Convert NumPy values recursively for audit metadata, keeping numerical types, array shape and nulls. Both reports pass strict JSON serialization. Non-finite values still fail strict writing. |

**Verification.** `tests/test_review_corrections.py` added 45 synthetic tests, all passing separately in 72.67 s. The full suite passed 285 tests in 275.59 s, zero failures or skips. JUnit test IDs matched all 240 existing and 45 new cases. The only warnings were the existing Dash deprecation and the intentional two-example rare-class fixture under three-fold stratification. The three-model smoke experiment passed in 6.29 s. All 66 local arrays matched the previous smoke run exactly.

**Impact.** Replayed saved DS1 predictions and calibration inputs without retraining benchmark models. All 90 pooled and fold confusion matrices, calibrated probabilities, weight choices, decisions and metrics agreed. The five stored iteration scores and selected count of 75 are unchanged. No new holdout evaluation, historical artifact rewrite or Part 1C work.

**Numerical limitation.** On the same 10,845-beat DS1 validation fold, reversing training order changed 82 Windows predictions at 1e-4 and zero at 1e-7. The external reviewer observed 28 and zero respectively. No convergence warnings occurred locally. See [the reproducibility note](docs/ECG_CALIBRATION.md#logistic-regression-reproducibility). The cause of the platform difference remains unverified. Historical solver settings are unchanged.

### Part 1C — Comprehensive ECG benchmarking and statistical analysis

**Status** — DS1 analysis and classical holdout comparisons published at `f73a632f58d21cc4f0ef53bdeeafb1e1196e7c50` with four open local review findings.

- **Objectives and issues** — Compare locked models, clarify F reporting and assess patient-level uncertainty (STAT-005, STAT-006).
- **Dependencies and data** — Reviewed Parts 1A and 1B, DS1, DS2 and DS2_STRICT. Prespecify endpoints and multiplicity handling.
- **Compute** — Sequential CPU fits and clustered resampling. Budget CNN runs separately after profiling memory and runtime.
- **Acceptance** — Retain sample-aligned predictions and subject tables locally. Publish protocol manifests, aggregate per-class and patient results and paired uncertainty with explicit resampling and model-selection limitations.

#### Opening analysis — archived DS1 predictions

- **Protocol** — [Analysis plan and results](docs/ECG_DS1_PAIRED.md) and [aggregate summary](docs/ecg_ds1_paired_summary.json). The contrasts were specified after the original results were known. All 15 rules use the same 50,969 beats from 22 subjects. No new training or holdout evaluation.
- **Implementation** — `src/biomed/evaluation/ecg_paired.py` and `scripts/eval_ecg_ds1_paired.py` reuse Part 1B audits and resample subject confusion matrices jointly. The primary three paired changes in four-class macro-F1 were −0.05534 (HistGB), −0.04214 (logistic regression) and −0.00418 (random forest). Only the HistGB adjusted interval excluded zero. Uncertainty is conditional on the fitted predictions.
- **Verification** — 10,000 paired draws, seed 42. Two executions produced identical aggregate and private files. Point metrics matched the published Part 1B scores. The full suite passed 299 tests in 216.78 s, including 14 new cases in `tests/test_ecg_paired.py`. No skips or failures. The Dash deprecation and rare-class fixture warnings persisted.

#### Locked classical holdouts

- **Plan** — [Protocol](docs/ECG_HOLDOUT_PROTOCOL.md) · [Results and reproduction](docs/ECG_HOLDOUT.md) · [Aggregate JSON](docs/ecg_holdout_summary.json) · [Adjusted intervals](docs/ecg_holdout_intervals.png). The plan preceded scoring. Training settings, maps and weights were frozen on DS1 before DS2 loading. Historical DS2 exposure still limits interpretation (STAT-005).
- **Scope** — Four sequential fits, 16 rules, one shared prediction table per estimator. The strict cohort used 47,527 beats from 21 unseen subjects. The conventional cohort added 2,134 beats from the subject shared across records 201 and 202. The run took 160.35 seconds with a peak process working set of 510.4 MiB.
- **Findings** — The strict raw N/S/V/F macro-F1 estimates were 0.6769 for HistGB 25, 0.5251 for logistic regression, 0.6442 for forest and 0.6572 for HistGB 75. All six primary paired intervals included zero. Both macro definitions, per-class results, F suppression and equal-patient accuracy are explicit (STAT-001, STAT-006). Fourteen of 10,000 strict subject draws lacked true F beats (STAT-003). Joint calibration and weighting reduced the four-class point estimates even as the probability Brier scores improved.
- **Files** — `src/biomed/evaluation/ecg_holdout.py`, `scripts/eval_ecg_locked.py`, `scripts/plot_ecg_locked.py`, `tests/test_ecg_locked.py` and the four linked artifacts. Local predictions, checksums and private subject tables remain under ignored `outputs/part1c/`.
- **Verification** — 40 focused tests passed. The full suite passed 312 tests in 194.94 s with no skips or failures. The 299 earlier test IDs and 13 new holdout cases were present. The known Dash deprecation and rare-class fixture warnings persisted. A separate calculation reproduced 32 confusion matrices, subject tables, probability metrics and all 12 paired four-class intervals from saved predictions. The aggregate summary matches the run result.
- **Limits** — The adjusted intervals describe fixed predictions from an internal cohort. No model was selected on DS2. CNN training and uncertainty from repeated fits remain outside the classical protocol. No Part 2 work.

### Part 1C.1 — Prediction integrity and protocol enforcement

**Status** — [Published on the research branch](https://github.com/TahaAbbasi211/biomed-ml/commit/201277e1eb6671665249f0f337ca0185c20b9a8b) on 2026-12-19. [CI](https://github.com/TahaAbbasi211/biomed-ml/actions/runs/50507554601) passed with 339 tests and four skips. [Integrity requirements and replay instructions](docs/ECG_INTEGRITY.md).

| Finding | Status | Change and evidence |
|---|---|---|
| REV-001 | FIXED for new runs, historical limitation documented | Aggregate checks missed within-fold swaps. Bind NPZ bytes and the summary to a separate manifest. Use pinned historical DS1 digests from both prior paired analyses. The 4,696-decision permutation now fails in both consumers. |
| REV-002 | FIXED | An alias could divert the probability audit. Enforce each source and use the exact audited arrays for policy fitting and paired analysis. Both consumers rejected a redirected raw source. |
| REV-003 | FIXED | A matching lock file alone allowed substituted live objects. Verify estimator types, pipeline options, learned state, maps, weights, DS1 alignment, rule sources and contrasts before loading DS2. Synthetic mutations failed before data access. |
| REV-004 | FIXED | Integer masks could index repeated rows. Require a nonempty one-dimensional boolean mask and validate the full input shapes and labels before indexing. |

- **Changes** — Added `src/biomed/evaluation/prediction_archive.py` and `tests/test_ecg_integrity.py`. Updated the nested generator, calibration plot audit, paired DS1 and holdout scripts and `src/biomed/evaluation/ecg_holdout.py`.
- **Tests** — The 61 focused cases passed. The full suite passed 346 cases in 214.51 seconds, retaining all 312 prior test IDs and adding 34 regression cases. No failures or skips. The existing Dash deprecation and intentionally rare class warnings persisted.
- **Replay** — The two DS1 analysis outputs matched the previous run byte for byte. All 66 smoke arrays matched. All three archived calibration figures and the aggregate JSON reproduced. A single fixed-settings classical replication took 170.94 s with a 529.0 MiB peak process working set. All 31 holdout arrays matched, including 16 decision and 10 probability tables. The same 32 confusion matrices and all paired intervals were recovered. There was no new model selection on DS2.
- **Limitations** — Historical checksums attest continuity since the earlier DS1 analysis. They cannot reconstruct missing generation-time provenance. Keep future manifest digests independently. Learned-state comparisons apply within the fitting process. Earlier exposure, class concentration and limited subject counts still apply. No CNN retraining or Part 2 work.

## Part 2 — CHB-MIT dataset expansion

**Status** — Completed for the frozen 30-recording pilot. [Release inventory](docs/CHBMIT_INVENTORY.md) and [artifact review policy](docs/CHBMIT_ARTIFACTS.md).

- **First pass** — Reconciled pinned metadata for 686 EDFs, 24 cases and 23 subject keys. Quarantined two disputed chb07 entries, one misnumbered chb09 event pair and ten missing chb24 entries. Twenty local EDFs passed checksum, montage and annotation checks. Their 69,371 seconds include 21 events and no fully seizure-free recordings.
- **Changes** — Added the offline inventory module and CLI. Strengthened summary validation and cache isolation in the window loader. Group chb21 with chb01 while retaining separate recordings. Corrected the historical benchmark's fold counts, guard precedence and offline processing description.
- **Verification** — All 22 CHB-MIT tests passed. The full local suite passed 363 tests in 118.31 seconds with all 346 prior test IDs, 17 new cases, no skips and the two existing warnings. Uncached reconstruction matched all 4,037 historical windows, labels, groups and channel names exactly.
- **Background pilot** — Froze the first eligible declared-zero RECORDS entry per original case before signal acquisition. Added ten verified files (439,049,216 bytes, 36,025 seconds) under ignored `outputs/part2/background-v1/`. The original dataset tree remains unchanged. The pilot has 30 files from ten people and 105,396 seconds of file time excluding gaps.
- **Low-memory extraction** — Added `scripts/pilot_chbmit.py` and `src/biomed/datasets/chbmit_pilot.py`. Map one EDF, filter whole channels separately, spool to temporary storage and extract features in batches of 32. The shared multichannel transform now converts at most 64 windows at once. Preserve all 26,346 full windows with record-relative sample positions, including 115 guarded windows marked separately. The initial scan and extraction took 86.94 s and peaked at 240.6 MiB on Windows.
- **Pilot validation** — All 376 local tests passed in 225.43 s with no skips or failures and two existing warnings. The 363 previous test IDs and 13 new tests in `tests/test_chbmit.py` and `tests/test_chbmit_pilot.py` were present. Checked every shard hash, shape, finite feature matrix, record, subject, sample position, label and tail duration independently. In a two-file comparison, all 1,794 common rows matched the published extraction code exactly. See the [pilot protocol and results](docs/CHBMIT_INVENTORY.md#controlled-background-pilot).
- **Replay** — A second extraction reproduced all 30 archive hashes and all summary fields except elapsed time. All 4,037 historical rows matched the labels, subject groups and 52 features from the original cached windows.
- **Publication review** — Reproduced all 26,346 feature rows with the previous reader, filter and extractor. Reconstructed the background selection and verified every window label independently. A direct Python call accepted an empty cohort despite the CLI checks. The CLI and extraction entry point now enforce the original pre-acquisition plan digest.
- **Review verification** — The corrected CLI reproduced all 30 archives byte for byte in 72.92 seconds. All 382 local tests passed in 162.88 seconds with zero skips and the two existing warnings. Six new cases reject empty, partial, reordered and altered plans before extraction.
- **Quality and timing** — [Part 2 signal review](docs/CHBMIT_QUALITY.md) covers 30 pilot recordings. Verified 22 small WFDB sidecars, including two outside the cohort. All 42 pilot event boundaries matched the summaries at 256 Hz. Ten files retain declared-zero status. The 13 disputed or unannotated release records remain quarantined.
- **Chronological index** — Added `src/biomed/datasets/chbmit_quality.py`, `scripts/quality_chbmit.py` and `scripts/plot_chbmit_quality.py`. Preserved sample positions, exact overlaps, identity and recording resets. The 26,346 full windows cover 105,384 seconds. Exclude 12 seconds of partial tails and 20 between-file gaps from window exposure.
- **Artifact review** — Five exploratory flags on raw channels identified 7,118 windows for inspection, including 306 of 367 ictal windows. No window was dropped or relabeled. Separate digital-sample calculations reproduced all flags on 474,228 channel-window pairs. A second offline run reproduced the JSON and all 30 archives byte for byte. The first run took 46.81 seconds and peaked at 234.9 MiB on Windows.
- **Quality tests** — 23 new cases passed in 13.35 seconds in `tests/test_chbmit_quality.py` and `tests/test_chbmit.py`. All 405 local tests passed in 223.71 seconds, retaining the 382 prior cases, with two existing warnings and no skips or failures.
- **Trace and spectrum review** — Added `src/biomed/datasets/chbmit_artifacts.py`, `scripts/review_chbmit_artifacts.py` and `tests/test_chbmit_artifacts.py`. Compared four exploratory intervals with within-record background across all 18 derivations. The signed digital samples exceeded declared EDF limits in 29 files. The range flags matched the raw endpoint and excursion masks. Hardware saturation remains unconfirmed.
- **Decision** — Keep every complete window, with quality flags separate from eligibility. Hypothetical deletion would lose 1,216 of 1,452 annotated seconds and all coverage of five seizures. An independent sample mask reproduced the interval result. The final review took 29.15 s and peaked at 290.4 MiB. Raw illustrations and per-subject tables remain local.
- **Final verification** — The 37 focused quality and artifact tests passed. All 419 local tests passed in 213.73 s with zero skips, no failures and two existing warnings. The pilot meets the inventory and timing criteria below. This completion does not cover the full release or establish clinical artifact labels.
- **Remaining limitations** — Source annotations are internally consistent within the pilot. Clinical adjudication and broader acquisition remain outside this milestone. The 13 disputed records stay quarantined.

- **Objectives** — Build a versioned file, subject, montage, chronology and annotation manifest. Add seizure-free exposure incrementally.
- **Dependencies** — Part 0, identity contract from Part 1, storage plan and annotation reconciliation.
- **Identified issues** — SCI-003–005, ENG-003, ENG-010, DOC-002.
- **Required datasets** — CHB-MIT release manifests, summaries, sidecars and approved EDFs including seizure-free files. Resolve chb07, chb24 and chb01/chb21 explicitly.
- **Compute** — CPU with bounded I/O, 16 GiB pilot, 60–80 GB free for full raw plus compact outputs.
- **Acceptance** — Counts reconcile with pinned manifests. Every selected file has verified integrity, units, channel mapping, subject, duration and known annotation status. Exclusions and gaps are reported. Unknowns cannot silently become negatives.

## Part 3 — Event-based seizure evaluation

**Status** — Complete for the frozen offline pilot.

- **Protocol** — [CHB-MIT event pilot](docs/CHBMIT_EVENTS.md) and [aggregate results](docs/chbmit_events_summary.json). Reused the verified feature reader in `chbmit_quality.py` with its existing labels-only interface preserved. The new `chbmit_events.py` and `seizure_events.py` evaluation modules retain every complete window and score record-local warning intervals against exact annotations.
- **Evaluation** — `scripts/eval_chbmit_events.py` fits 90 inner and ten outer patient-exclusive logistic pipelines. All 26,346 windows, including 115 guards, received one held-out score. Training excludes guards. The 105,384 scored seconds exclude gaps and partial tails. `scripts/plot_chbmit_events.py` keeps patient-level plots local.
- **Findings** — Fixed 0.50 detected 15/21 with 563 false notifications and median delay 10 s. All ten inner selections missed the exploratory alarm budget and chose 0.99 by fallback. This detected 10/21 with 68 false notifications and median delay 23.5 s. Patient bootstrap intervals use 2,000 draws. Paired comparisons were added after initial inspection.
- **Checks** — Runs of 87.68 and 91.61 seconds reproduced all scores and fold decisions. Independent sequential replay reconciled notification boundaries, event matches, misses and exposure. Separate calculations verified paired intervals. The 34 new tests passed in 12.55 seconds. The full suite passed 453 tests in 231.81 seconds with no skips or failures and two existing warnings.
- **Error review** — [Independent sequential replay](docs/CHBMIT_EVENT_REVIEW.md) and [review counts](docs/chbmit_event_review.json) cover every alarm and miss. Added `chbmit_event_review.py`, `scripts/review_chbmit_events.py` and synthetic controls. A third CPU evaluation took 76.46 s and reproduced all held-out archives and the fold audit byte for byte. The CLI now prints a digest for later verification.
- **Interpretation** — One nested miss involved a warning already active at onset, three had a high score without a new trigger and seven stayed below threshold. Of 68 false notifications, 46 followed flagged window pairs. Only three patients had a higher flagged rate. One- and three-window replays remain exploratory. No rule was selected from outer results.
- **Final validation** — All 50 focused cases passed in 11.39 s, including 16 additional replay and integrity tests. All 469 local tests passed in 225.61 s with zero skips, no failures and two existing warnings.
- **Remaining limitations** — Ten selected patients and retrospective filtering limit interpretation. Changes after this inspection need separate validation. Streaming and external validation remain deferred.

- **Objectives** — Preserve chronological test exposure and implement event matching, missed-event accounting, latency, warning time and false alarm rates.
- **Dependencies** — Part 2, prespecified alarm rules, time base and eligibility policy.
- **Identified issues** — SCI-003–005, STAT-001, STAT-003, DOC-002.
- **Required datasets** — Verified continuous CHB records including seizure-free periods, interval labels and synthetic timelines.
- **Compute** — CPU, 8–16 GiB, linear passes over indexed scores. Profile longer recordings.
- **Acceptance** — Golden timelines cover duplicate detections, boundary events, gaps and no-event periods. Every missed event and eligible hour reconciles. No negative thinning on test. Report per-subject and pooled results, clearly identifying offline scores.

## Part 4 — Causal signal processing

**Status** — Complete for the research replay and paced software pilot.

- **Architecture** — [Signal clocks and limitations](docs/CAUSAL_SIGNALS.md) and [aggregate measurements](docs/causal_replay_summary.json). Added `streaming.py`, `streaming_inference.py` and `evaluation/causal_replay.py`. The CHB reader supports bounded EDF blocks. Each stream requires contiguous record-local offsets or an explicit restart. Source rates, lead identities and units are checked.
- **EEG** — Forward SOS filtering, anti-alias FIR and stateful decimation feed 52 trailing-window features. Refit the original grouped logistic protocol on 26,346 causal rows. Fixed and nested policies detected 14 and 11 of 21 events with 545 and 53 false notifications. The nested rate was 1.81/h. The ten-patient pilot remains exploratory.
- **ECG** — MLII energy detector and seven past-only descriptors on DS1. Matched 49,306 of 51,021 references with 225 unmatched candidates. Median nominal confirmation delay was 66.67 ms. No annotations entered detection. No DS2 experiments or causal rhythm classification.
- **Checks** — `scripts/replay_causal.py` took 188.47 s for ECG and 578.86 s for EEG. `scripts/check_causal_prefix.py` verified real-data chunk invariance and suffix perturbation, including 30 unchanged EEG warning decisions. All 32 new tests passed in 15.18 s. All 501 tests passed in 241.48 s with no skips, no failures and two existing warnings.
- **Review** — [Timing, errors and stress tests](docs/CAUSAL_REVIEW.md) and [aggregate results](docs/causal_review_summary.json). Added `scripts/review_causal.py`, `evaluation/causal_review.py` and `tests/test_causal_review.py`. Independent ECG reconstruction matched every anchor and confirmation. Of 1,715 misses, 1,606 had nearby candidates only below the energy gate. ECG median simulated delivery was 108.46 ms. One EEG alert in a 96 s paced trial returned 14.009 s after onset. All 384 packets met the 250 ms software deadline.
- **Interpretation** — Paired patient resampling on matched nested predictions gave a mean change of −0.511 false notifications/h (95% interval −1.267 to 0.033). Low gain and flat channels impaired the stress controls. No operating point changed.
- **Final verification** — All 50 focused cases passed in 6.19 s, including 18 new review tests. The full suite passed 519 cases in 171.74 s with zero failures, no skips and two existing warnings. Separate calculations verified the paired intervals and group delays. Repeated detector audits agreed on all DS1 counts.
- **Remaining work** — SCI-006, SCI-007 and ENG-011 are addressed for the new paths only. The historical Streamlit interface and bundles remain offline. Electrode quality safeguards, live device latency, streaming CNNs and external validation remain open.

- **Objectives** — Define ECG and EEG decision clocks, causal filtering, resampling, beat detection, bounded past context and reset rules.
- **Dependencies** — Parts 1–3, agreed latency budgets and baseline feature contracts.
- **Identified issues** — SCI-006, SCI-007, SCI-009, SCI-013, ENG-011, DOC-002.
- **Required datasets** — Raw MIT-BIH ECG, continuous CHB EEG and synthetic impulses, steps and gap fixtures.
- **Compute** — CPU replay in bounded chunks, 8–16 GiB. Separate training runs for altered inputs.
- **Acceptance** — Future perturbations leave already issued predictions unchanged. Arbitrary chunking matches reference replay within tolerance. Warm-up, alignment, actual latency and offline comparisons are documented.

## Part 5 — Cross-patient generalization

**Status** — Development study and local review complete. External confirmation remains open.

- **Protocol** — [Prespecified arms](docs/GENERALIZATION_PROTOCOL.md) and [study report](docs/GENERALIZATION.md) on the ten-person CHB-MIT pilot and 22 MIT-BIH DS1 people. No DS2, target-label adaptation or external validation.
- **Implementation** — Per-record histories, verified causal feature snapshots, nested EEG threshold selection, candidate-level ECG models, detector error accounting, distribution profiles, paired patient resampling and local reports. No historical model replacement.
- **ECG** — Past morphology raised pooled end-to-end four-class macro-F1 from 0.3653 to 0.4140, with gains in 16 of 22 people. Pooled V recall declined from 51.06% to 49.97%. The separate lower detector gate improved V localization but raised extras from 225 to 683.
- **EEG** — At 0.50 the tree detected 18/21 events with 212 false alarms versus 14/21 with 545 for the reference. Under nested selection the tree detected only 2/21 with 126 false alarms. Past context detected 13/21 with 77 versus 11/21 with 53 for the reference. No policy generalized at the one-per-hour budget.
- **Artifacts** — [Aggregate results](docs/generalization_summary.json) come from the one-second EEG replay and DS1. Detailed patient tables, plots, OOF predictions and a 32-second numerical control remain under ignored local outputs. The preparation and evaluation scripts use fresh directories.
- **Initial verification** — 13 focused tests passed in 10.41 s. The full suite passed 532 tests in 235.14 s with two existing warnings and no skips. All 519 prior test identities remain present. The one-second EEG reference reproduced all ten Part 4 fold audits. The reference ECG detector reproduced all 22 per-record counts.

### Part 5 review

- **Evidence** — [Review protocol](docs/GENERALIZATION_REVIEW_PROTOCOL.md), [results and failure analysis](docs/GENERALIZATION_REVIEW.md) and [aggregate JSON](docs/generalization_review_summary.json). The original study informed the amendments. No holdout or external claims.
- **EEG** — The new floor blocks silent inner solutions. A separate trailing-quantile rule detected 20/21 events with the tree at 2.73 false alarms/h. Five of ten people exceeded the target. An independent sequential check reproduced the 12 policies and model combinations.
- **ECG** — Rebuilt histories and refitted 22 DS1 folds. Lowering the gate increased V recall to 62.04%, or 69.24% with a separate V decision weight. The four-class patient-mean intervals for change include zero. Independent replay confirmed 51,045 anchors and both error tables.
- **Final verification** — 32 focused tests passed in 12.91 s including 19 new review cases. The full suite passed 551 tests in 112.35 s, with no skips and two existing warnings. The original, frozen-model and refitted numerical comparisons are documented.
- **Remaining limitations** — Alert concentration, poor S and F performance, sensitivity to refitting and reused cohorts. No operating point was promoted. Confirm the frozen interventions on separate subjects.

### Original scope

- **Objectives** — Quantify heterogeneity, test shift hypotheses and evaluate calibration or adaptation under explicit availability rules.
- **Dependencies** — Parts 1–4 and a frozen development-only tuning plan.
- **Identified issues** — SCI-002, SCI-008–012, STAT-004–006, DOC-004.
- **Required datasets** — Subject-identified CHB and MIT-BIH cohorts. Bonn for excerpt-level controls only.
- **Compute** — CPU for compact features, hours possible for repeated LOPO. Optional CUDA for CNNs, minibatched validation and profiling first.
- **Acceptance** — No identity overlap or test-label tuning. Report all patient scores, event support, calibration, failure cases and results for chb18/chb22 under prespecified analyses. Adaptation and zero-shot performance remain distinct.

## Part 6 — Statistical rigor

**Status** — Complete for the development cohorts. The [statistical review](docs/STATISTICAL_REVIEW.md) and its [amendment](docs/STATISTICAL_REVIEW_PROTOCOL.md) document limits on inference.

- **Evidence** — [Analysis plan](docs/STATISTICAL_PROTOCOL.md), [statistical report](docs/PATIENT_STATISTICS.md), [aggregate results](docs/patient_statistics_summary.json) and [paired effect plot](docs/patient_effects.png). The eight comparisons were specified after the Part 5 development results were known.
- **STAT-001 and STAT-003** — 20,000 paired whole-patient draws per modality. Separate patient and pooled effects, explicit support and delete-one ranges. Fifteen EEG and 33 ECG refits assess changes in training composition. Combined retraining intervals remain open.
- **STAT-002** — Seven exploratory sign-flip tests. The eighth V-weight recall comparison is mechanically monotone, so its p-values are withheld and its Holm slot receives one. The smallest adjusted p-value is .09375. The nominal Bonferroni percentile intervals retain all eight slots. Simulated small cohorts show undercoverage even with independent normal effects.
- **STAT-004 and STAT-006** — Joint within-record block permutations, per-class results, three- and four-class macro-F1 and a supported-class sensitivity analysis. Historical analyses remain intact.
- **STAT-005** — No new holdout selection. External confirmation is deferred. SCI-002 and ENG-005 safeguards are retained. The analysis uses fixed Part 5 outputs and checks probability alignment and common clocks.
- **Results** — One patient accounted for the adaptive tree's entire sensitivity gain over the fixed tree. Lower-gate ECG four-class macro-F1 rose by .0343 pooled versus .0110 per patient. No change to a default or clinical recommendation.
- **Review** — Rebuilt patient histories and verified membership and outcomes across 48 fits. Calculated deletion influence and variance within and between three training rounds. Simulated 12 scenarios plus a correlated null family, each with 2,000 cohorts. Preserved all original effect estimates, intervals and previous study outputs.
- **Checks** — The initial 15 focused and 566 full tests passed. Review added 12 regression cases. All 27 focused tests and 578 local tests passed with no skips and two pre-existing warnings in the full suite. Independent calculations verified 16 primary change intervals, seven sign distributions, Holm, all eight deletion analyses and all five refit variance decompositions.

- **Objectives** — Define primary estimands, clustered uncertainty, paired null tests, multiplicity correction and repeated-fit variability.
- **Dependencies** — Parts 1–5. Freeze primary hypotheses before comparison.
- **Identified issues** — STAT-001–006, SCI-002, ENG-005, DOC-005.
- **Required datasets** — Versioned fold assignments, OOF predictions, event and exposure tables, training data for refits and synthetic clusters.
- **Compute** — CPU, 8–16 GiB for score resampling. Retraining multiplies model costs by repeats and folds.
- **Acceptance** — Independent reference tests reproduce point and interval estimates. Missing-class and tie rules, paired alignment, valid draws, pooling, retraining scope and comparison families are explicit.

## Part 7 — External validation

**Status** — Complete for the locked independent-site pilot, local replication and diagnostic review. Broader external and clinical validation remain open.

- **Evidence** — [Protocol](docs/EXTERNAL_PROTOCOL.md), [external study](docs/EXTERNAL_VALIDATION.md), [aggregate measurements](docs/external_validation_summary.json). Source-only refits on the CHB-MIT pilot and MIT-BIH DS1. No DS2 selection, external recalibration or change to existing defaults.
- **EEG** — Four complete Siena recordings yielded 4.16 scored hours. No detected seizures out of four and four false alarms. Verified the physical montage, decision clocks and common exposure. Three declared durations differ from their EDF by 20 s. Larger independent monitoring with event-free recordings remains necessary.
- **ECG** — One full excerpt from each of 32 INCART Holters. Four-class macro-F1 .5459 pooled and .4233 per person. Excluded five pre-start annotations and retained 13 unsupported beats for detection only. Verified the full-pipeline matrices and bootstrap calculations.
- **Checks** — All 20 new synthetic controls passed in 12.74 s. The full local suite passed 598 tests in 291.27 s with zero skips, zero failures and two existing warnings. The original 578 test identifiers were preserved. Reconstructed bipolar EEG and calibrated lead II from raw digital samples and independently checked all eight primary intervals.
- **Review** — [Diagnostic plan](docs/EXTERNAL_REVIEW_PROTOCOL.md), [failure analysis](docs/EXTERNAL_REVIEW.md) and [aggregate results](docs/external_review_summary.json). Source-only refits reproduced all 136 archived arrays, patient histories and scientific results. The reporter now rejects changed archives, incorrect patient assignments, implausible clocks, mismatched labels and inconsistent aggregate metrics.
- **EEG failures** — No Siena score reached .50 at 63 in-event decisions or 103 decisions with margins of 20 s. Median fully contained event scores fell from .8720 in CHB-MIT OOF to .0451. Reduced amplitude and greater spatial concentration warrant investigation. Four events cannot identify a causal mechanism.
- **ECG failures** — Among S and F errors on reference beats, classification after matching accounted for 307/314 and 98/106 respectively. A secondary confidence check found 640 incorrect calls among 680 matched F predictions scoring at least .99. Comparable DS1 OOF counts were 44/70. These scores are unsuitable as estimates of individual reliability.
- **Final checks** — 19 additional review controls. All 39 external tests passed in 10.72 s. All 617 local tests passed in 214.05 s with zero skips, zero failures and two existing warnings. Independent tallying reproduced the event-window counts, class deletion ranges and high-confidence error counts.
- **Limitations** — Treat both pilots as exposed in any subsequent selection. No shared cross-site identity key exists. Investigate candidate changes on development data and evaluate them on fresh independent cohorts including seizure-free monitoring.

- **Objectives** — Evaluate locked models and preprocessing on independent sites or cohorts with compatible endpoints.
- **Dependencies** — Parts 1–6, external dataset selection, authorized access, mapping and a frozen analysis plan.
- **Identified issues** — SCI-012, SCI-013, STAT-005, ENG-001, ENG-010, ENG-011.
- **Required datasets** — Verified Siena and INCART 1.0.0 files with pinned inventories and declared inclusion rules. Subject independence rests on separate recruitment sites and source identifiers.
- **Compute** — About 0.94 GB of external signals. Single-thread EEG source preparation, fit and replay took 56.50 s. ECG took 113.02 s. Downloads excluded.
- **Acceptance** — Report inclusion, exclusions, harmonization, population shift, missingness and independent estimates with intervals. Separate external evaluation from recalibration or adaptation.

## Part 8 — Software engineering and reproducibility

**Status** — Implemented and reviewed against the Part 7 parent `7aa24bb`. See the tests workflow on the published commit for hosted results.

- **Evidence** — [Reproduction guide and limitations](docs/REPRODUCIBILITY.md). All 47 repository YAML configurations constructed successfully. New runs bind an experiment configuration, package code and environment, ordered input population, outer partition identities, actual model input dimensions and result digests. Verification and strict replay are separate operations.
- **ENG-001, ENG-004 and ENG-008** — Enforced fresh output directories, staged result publication, model export scope, no-replacement bundle writes and reporting of fitted waveform dimensions. The configuration contract rejects duplicate YAML keys, conflicting split options and unsafe group settings. Cross-validation, OOF and permutation checks survive optimized Python.
- **ENG-002, ENG-010 and ENG-011** — Hash selected raw bytes and decoding code for caches. Check array integrity and available storage, validate strict EDF inputs and preserve actual ECG lead assignments. Historical cache files are untouched. The low-level generic EDF reader retains its legacy behavior.
- **ENG-003, ENG-005, ENG-006, SCI-010, SCI-011 and TEST-001** — Retained previous bounded feature processing, probability alignment, indexing, grouped fitting and patient-identity tests. The legacy CHB-MIT dataset loader still materializes selected windows. Use the bounded continuous processing path for larger studies.
- **ENG-007** — Bounded upload reads and parsing, finite-value and flat-segment checks and explicit EEG tail reporting. The text format cannot independently verify sampling rate or units.
- **ENG-009 and TEST-002** — Built and installed a 0.2.0 wheel in isolated Windows environments. Verified installed CLI replay, serialization, all 66 Python modules and real TreeSHAP. Added Windows/Linux tests, CPU CNN and clean wheel jobs.
- **Review** — Reproduced numeric class keys becoming strings on replay and incomplete provenance passing verification. Preserved typed mapping keys, required source and environment metadata, and made comparisons detect lost summaries. Added direct holdout mask, recording and patient checks. Checked 20 EDF layouts and 44 ECG headers without fitting signal models.
- **Tests** — Initial run 671 passed. Final review 683 passed in 243.68 s with zero skips, zero failures and two existing warnings. All 617 earlier tests and 66 Part 8 cases passed, including 12 added during review. The suite exercised 23 CNN-related cases and three Streamlit tests.
- **Replays** — Source and isolated wheel runs produced byte-identical summary JSON and fold CSV files for Heart logistic regression and nested logistic regression on 303 rows. Mean F1 was .8206 and .8364 respectively. No new external or DS2 model evaluation.

- **Objectives** — Harden schemas, group routing, cache invalidation, storage bounds, packaging, experiment provenance and CI.
- **Dependencies** — Validated interfaces from Parts 1–6 and external I/O requirements from Part 7.
- **Identified issues** — ENG-001–011, SCI-010, SCI-011, TEST-001, TEST-002.
- **Required datasets** — Synthetic contract fixtures, metadata-only split checks and optional local benchmark snapshots.
- **Compute** — Windows and Linux CPU runners, 8–16 GiB for tests, temporary isolated build space.
- **Acceptance** — Clean wheel install and CLI smoke tests pass. Optional CNN and SHAP environments are tested explicitly. Source changes invalidate affected caches. Results are immutable, namespaced, traceable and recoverable from a manifest.

## Part 9 — Streamlit application

**Status** — Implemented, reviewed and verified locally on the research branch. See the tests workflow on the published commit for hosted results.

- **Interface** — [Signal explorer and input guide](docs/STREAMLIT.md). Offline inspection uses synthetic examples by default, with separate upload and opt-in local record modes. Causal replay uses only synthetic prefixes and the Part 4 processors. No live acquisition or clinical alerting.
- **SCI-013** — Removed mean-threshold EEG verdicts and fixed R–R substitutions from the app. Show individual scores and normalized entropy with the top-two gap. Unconfirmed or incomplete ECG context allows waveform inspection only. Upload provenance and actual acquisition conditions remain unverifiable.
- **ENG-001 and ENG-007** — Restricted scoring to the two reviewed bundle digests and checked model inputs. Limited uploads to 2 MiB and 200,000 values. Local data access defaults to disabled. The app creates no training runs, models or waveform caches. Original training membership remains unverified.
- **DOC-001 and DOC-003** — Default to the strict MIT-BIH list, disclose conventional subject overlap, correct Bonn labels in the app, model card and figure generator, and retain the original figure with a correction note.
- **Verification** — 737 tests passed in 283.84 s on Windows, with zero skipped, zero failures and two existing warnings. All 683 Part 8 cases were preserved. Added 54 cases, including negative upload controls, model identity, context parity, replay clocks and Streamlit state. Chrome checks covered desktop and 390 px widths, mode switching, private browsing and upload abstention. One local Bonn F recording (23 windows, 21 features) and MIT-BIH 100 (2,271 beats, 90 features) gave identical feature arrays, scores and decisions across the app and reference paths. No benchmark or model selection was performed.
- **Review corrections** — Rejected ambiguous missing fields and unsafe EEG tail values. Inconsistent shared ECG waveform samples now allow preview only. Preserved nonzero score information near the display limits, hid internal errors and limited the cached forest to one worker. Allowed multipart overhead separately from the 2 MiB file limit. Locked confirmed uploads until cleared or unconfirmed so a client-side rejection cannot be mistaken for a new result.
- **Final verification** — 752 tests passed in 98.19 s with no failures or skips and two known warnings. All 737 initial cases were retained. All 72 focused tests passed, including 15 new review regressions. Independent comparisons matched for 400 score vectors and both local feature and inference paths. Two Chrome sessions processed maximum-size synthetic inputs independently. The final server peak working set was about 266 MiB. The browser rejected an additional byte.
- **Open limits** — Calibration, device connectivity, real-time guarantees, deployment controls and sustained multi-user performance remain unverified.

- **Objectives** — Match input contracts to training, bound resources, distinguish supported and unsupported inputs and prevent misleading interpretations.
- **Dependencies** — Parts 1, 4 and 8, approved bundle schema and intended-use boundaries.
- **Identified issues** — SCI-013, ENG-001, ENG-007, DOC-001, DOC-003.
- **Required datasets** — Synthetic upload fixtures and authorized local reference examples with verified preprocessing.
- **Compute** — CPU, 4–8 GiB for bounded smoke tests. Measure concurrency before deployment.
- **Acceptance** — Verified bundle and input parity, negative tests for malformed and oversized inputs, explicit privacy and context warnings, accurate split labels and no clinical interpretation of uncalibrated scores.

## Part 10 — README and scientific documentation

**Status** — Documentation and local review complete. Historical run provenance remains incomplete.

- **Evidence** — The [README](README.md) and [research results](docs/RESULTS.md) separate sampled windows, event timelines, annotated beats, detected candidates and tabular rows. The [index](docs/results_index.json) binds 11 aggregate reports at `1a86c884ea6fa25c82c89fd559160857a0d36c65` to ten generated blocks and two figures. No signal study was rerun.
- **Model cards** — Updated [Bonn](docs/model_card_eeg.md), [CHB-MIT and Siena](docs/model_card_chbmit.md), [MIT-BIH and INCART](docs/model_card_ecg.md) and [Cleveland](docs/model_card_heart.md) with inputs, label definitions, availability, selection, uncertainty and failure modes.
- **DOC-001–005** — Clarified the shared MIT-BIH subject, CHB-MIT offline filter and guard order, Bonn recording conditions, historical F suppression and per-fold weights. Distinguished the log-probability sigmoid fit from the weighted decision rule. Earlier figures and summaries retain their original bytes.
- **STAT-001, STAT-002, STAT-005 and STAT-006** — Separated pooled and patient estimates, corrected the historical bootstrap interpretation, retained DS2 design exposure and reported NSV alongside NSVF. The [EEG figure](docs/eeg_event_burden.png) includes all four Siena misses. The [ECG figure](docs/incart_recall.png) shows INCART S recall of 68.5% pooled versus 26.8% with equal patient weighting.
- **Verification** — `python scripts/build_research_docs.py --check` passed. A second local build reproduced both PNGs and the index byte for byte. All 12 [documentation tests](tests/test_research_docs.py) passed separately. The complete suite passed 764 tests in 99.61 s, with no failures or skips and the two existing Dash and rare-class warnings. The README Cleveland logistic example reproduced all folds and metrics in an isolated output directory.
- **Remaining limits** — The index identifies aggregate artifacts and endpoints. Several archives lack original training run IDs or record uncommitted source changes. The generated checks cover marked blocks. Narrative interpretation and historical figures still require editorial review. The development and external cohorts remain exposed.

### Part 10 review

- **Scientific checks** — Recomputed accuracy, NSV and NSVF macro-F1 and per-class F1 from 90 nested and 32 holdout confusion matrices. Verified all six adjusted strict intervals include zero. Clarified event cutoff, false alarm exposure, batch scoring after candidate confirmation and the difference between beat-weighted and patient-weighted recall.
- **Evidence integrity** — Checked all 11 inputs against the recorded Git snapshot. Pinned their combined digest separately from the generated index. Four negative controls cover changed source data, duplicate blocks, altered table values and damaged figures. A repeat build preserved both figures, six Markdown pages and the index byte for byte.
- **Presentation** — Inspected local GitHub-flavored Markdown previews in Chromium at 390 and 960 pixels. All README tables fit at both widths. Detailed research tables can scroll on narrow screens. Verified local links and anchors. The preview excludes remote status badges.
- **Final tests** — All 16 documentation cases passed separately. The complete local suite passed 768 tests in 106.81 s with zero skips, zero failures and the two existing warnings.

### Original scope

- **Objectives** — Reconcile published claims, protocol history, figures, model cards and downloadable summaries.
- **Dependencies** — Parts 1–9 and a frozen evidence inventory.
- **Identified issues** — DOC-001–005, STAT-001, STAT-002, STAT-005, STAT-006.
- **Required datasets** — Versioned aggregate results, source descriptions and split manifests.
- **Compute** — CPU documentation build and figure rendering, typically under 8 GiB.
- **Acceptance** — Every quantitative claim resolves to a run ID and endpoint. Label definitions, patient counts, availability times, limitations and confidence intervals agree across all formats.

## Part 11 — Research manuscript foundation

**Status** — Manuscript foundation and internal scientific review complete. Author approval and external peer review pending.

The [manuscript](docs/manuscript/ARTICLE.md) examines two retrospective external pilots. It separates source development from transfer, protocol-defined outcomes from later diagnostics, and pooled estimates from means across people. The [review package](docs/manuscript/README.md) maps each table and figure to aggregate evidence at `d7365752b74ea6c9e96d8eef1d2346ec3afd918b`.

- **Evidence** — The alarm detected 20 of 21 development seizures and none of four Siena seizures in 4.16 scored hours. No in-event Siena decision passed the raw score gate. A zero-width resampling interval cannot establish precision. In INCART, four-class macro-F1 was 0.5459 pooled and 0.4233 averaged over 32 people. The error matrix includes detector misses and extra candidates.
- **Reconstruction** — `scripts/build_manuscript.py` checks ten inputs and both plan hashes, reconstructs four tables, exports CSV and draws the EEG score figure. The ECG recall figure comes from Part 10. `scripts/render_manuscript.py` produced an eight-page local review PDF. The CSV and PDF exports stay under `outputs/part11/`. Table reconstruction uses public aggregates only.
- **Verification** — The first draft passed 777 tests. After review, 780 tests passed in 279.65 s, including 12 manuscript tests. No failures or skips. Warnings concerned Dash hook syntax and a synthetic rare class. All 28 focused documentation tests passed. Both documentation checks passed. The ten inputs matched the Git snapshot. Regenerating the EEG plot reproduced its bytes. All eight final pages matched the visually reviewed renders.
- **Review corrections** — Reconciled 13 references with the source publications and dataset pages. Clarified the protocol timeline, earliest feasible ECG matching, repeated background frames, and the difference between fixed and supported class averages. Added tests for small-cohort inference, class denominators and the eight-slot Holm correction.
- **Independent calculation** — A separate local implementation checked archived outcomes without refitting. It recovered the CHB-MIT detection and false-alarm counts, the INCART matrix and all primary external percentile bounds. Exhaustive enumeration of the 256 Siena resamples showed why 81 have no false alarms. All four exported tables remained unchanged. No individual predictions are included.
- **Limits** — The aggregate build cannot independently check raw annotations, repeat model fitting or infer the protocol date from its hash. Authors must review data terms, ethics and consent, contributions, disclosures and venue requirements. The draft makes no claim of prospective registration or clinical readiness. No submission or release took place.

### Original scope

- **Objectives** — Draft methods, cohort flow, evaluation plan, results, limitations, reproducibility and data-use statements.
- **Dependencies** — Parts 6–10 and resolved research questions.
- **Identified issues** — SCI-001–007, STAT-001–006, DOC-001–005.
- **Required datasets** — Frozen analysis tables, external evidence, eligibility flow and primary source references.
- **Compute** — CPU writing and rendering. Budget any additional experiments separately.
- **Acceptance** — Primary and exploratory analyses are distinguished. Sample units, attrition, uncertainty and failure modes are auditable. Independent review can reconstruct each main table without private data disclosure.

## Part 12 — Final validation and release preparation

**Status** — Local validation and final package review complete. [Hosted results](https://github.com/TahaAbbasi211/biomed-ml/actions/workflows/tests.yml) are tracked per commit. A public release requires separate authorization.

The [validation guide](docs/RELEASE_VALIDATION.md) and [aggregate results](docs/release_validation.json) cover a working-tree candidate based on `171594aab0fa5bafc3bb62ce7adcb735eb5fd298`. The library stays at 0.2.0. The validation did not publish a release, create a tag or update any model.

- **Packaging** — Added an explicit source manifest, package description and repository link, a [distribution checker](scripts/check_release.py), 18 [regression cases](tests/test_release.py) and a source-to-wheel comparison in CI. Removed saved workstation paths from four notebook startup cells while retaining their analysis results. The wheel contains 67 modules. Two builds and the wheel rebuilt from the source archive matched byte for byte. Compressed source bytes differed, with the same 79 file payloads.
- **Local verification** — The full suite passed 798 tests in 313.37 s, with no failures or skips and two known warnings. A 221-test subset passed in 36.17 s against the installed package in a separate checkout copy. Final review added checks for wheel compatibility, links, CLI case and generated source build settings. The isolated CLI, dependency checks, optional TreeSHAP, pinned ECG and EEG demo examples and all 47 configuration constructors passed. Aggregate documentation and manuscript checks passed.
- **Replay** — The isolated package reproduced both Cleveland logistic experiments, Bonn random forest and the fixed 25-iteration DS1 HistGB run. All four matched population and fold identities, summary bytes and fold CSV bytes. The DS1 run agreed with the 75 archived fold statistics within 1e-12. Separate checks covered synthetic nested calibration and archived CHB-MIT, Siena and INCART predictions. These checks do not expand the patient cohorts or establish clinical utility.
- **Integration** — A read-only merge simulation of the committed Part 11 tip with `origin/main` at `baf360c093aa165a42291b72e6889c75fff2c64c` was conflict-free. For integration, require successful hosted jobs and check that the merge preserves the reviewed tree. Independent hardware replication, a full neural refit and public package distribution remain outside these checks.

### Original scope

- **Objectives** — Verify release artifacts, reproduce key results in a clean environment and document remaining limitations.
- **Dependencies** — Parts 1–11 and a release candidate chosen after review.
- **Identified issues** — Entire register, especially SCI-001, SCI-002, ENG-001, ENG-008, TEST-001 and TEST-002.
- **Required datasets** — Pinned authorized snapshots, synthetic release fixtures, expected metrics and bundle digests.
- **Compute** — Independent CPU build and benchmark machine, adequate storage for the approved cohort and accelerator access for any claimed neural reproduction.
- **Acceptance** — All release checks pass with declared tolerances. Critical discrepancies are resolved, residual risks documented, artifacts verified and sensitive files excluded. Publication or distribution requires separate authorization.
