# Part 12 · Release validation

For the current patch, see the [v0.2.1 notes](releases/v0.2.1.md). This record describes the original pre-release checks. The [v0.2.0 release](https://github.com/TahaAbbasi211/biomed-ml/releases/tag/v0.2.0) adds explicit license metadata and updated documentation. Use its attached `SHA256SUMS` to verify downloads. The earlier hashes below identify the local candidate only. Use a full Git clone for checks that read the demo models or Cleveland data.

[Research results](RESULTS.md) · [Run manifests](REPRODUCIBILITY.md) · [Limitations](LIMITATIONS.md) · [Manuscript](manuscript/ARTICLE.md)

The candidate is a local build of the Python research tools. The working tree includes the packaging and validation changes described here on top of `171594aab0fa5bafc3bb62ce7adcb735eb5fd298`. The library version remains 0.2.0. No public release, tag, clinical approval or distribution authorization follows from these checks.

## What belongs in each artifact

| Artifact | Intended contents | Verification |
|---|---|---|
| Wheel | Python modules, CLI definitions, package metadata and MIT license | Check the exact file list, regular file types, RECORD hashes and sizes, compatibility tags, distribution requirements, case-sensitive CLI names and module contents. Install outside the checkout. |
| Source distribution | The same sources, build metadata, README and license | Check member paths, file types, contents and the generated setup.cfg settings, then build another wheel. |
| Research checkout | Source, tests, app, documentation, study scripts, YAML, two reviewed demo bundles and the existing Cleveland example | Run tests, verify aggregate inputs and check bundle identities before loading. Obtain additional recordings separately under their source terms. |
| Local only | Full run folders, patient histories, caches, downloaded data, audit originals and private logs | Keep outside both packages and outside Git. |

The original source distribution included an incomplete test suite that depended on absent scripts, configs and data. The build now omits that suite. Run the tests from the checkout. The four exploration notebooks use a location-independent startup message. Their scientific outputs were retained.

## Local results

The [aggregate build record](release_validation.json) identifies the candidate by input and output digests. The base commit precedes the packaging changes. The checks apply to the identified bytes. CI repeats the build for each commit using its own source epoch.

Two builds used separate source directories on Windows with Python 3.12.10, setuptools 84.0.0 and the same source epoch. Both wheels and the wheel rebuilt from the first source archive were byte-identical. The compressed source archives differed. All 79 regular file paths and their contents matched. The payload digest hashes the UTF-8 output of Python `json.dumps(mapping, sort_keys=True)` with default separators, mapping archive paths to hexadecimal SHA-256 digests of the uncompressed files. This comparison excludes timestamps and permissions.

The isolated virtual environment installed the rebuilt wheel with the constraints in [requirements.txt](../requirements.txt). The dependency check and the [CLI smoke test](../scripts/check_wheel.py) passed. All 67 Python files matched the checkout after newline normalization. The editable development environment still reports distribution version 0.1.0. The installed candidate reports 0.2.0. The package code digest agreed across both. The core installation contained no Streamlit, SHAP or PyTorch.

After checking the core, we installed the explain extra with SHAP 0.54.1 in the same disposable environment. Dependency checks, CLI tests and the nonzero TreeSHAP calculation on 20 synthetic examples passed. A separate copy of the proposed checkout also reproduced the original wheel bytes and source payload. These are local Windows results. Check the [hosted workflow](https://github.com/TahaAbbasi211/biomed-ml/actions/workflows/tests.yml) for the corresponding commit. Its results are separate from the local snapshot.

### Audit coverage

The development environment passed 798 tests in 313.37 seconds, with no failures or skips. This includes 18 new package and notebook tests. Final review added four negative controls covering an incompatible wheel tag, a wheel link, changed CLI case and altered build settings. The two warnings were a Dash pytest hook deprecation and an intentional small-class fixture. The suite exercised all 47 YAML configurations, ten of them strict ECG configurations.

After adding pytest to the disposable environment, 221 of those same tests passed against the installed package in 36.17 seconds. This subset ran in a separate source copy without local patient files. It covered identity, training safety, group routing, calibration, run reproducibility, synthetic demos, release validation, research documentation and the manuscript.

| Audit findings | Evidence in this check | Residual limitation |
|---|---|---|
| SCI-001, TEST-001 | The [local population test](../tests/test_ecg_strict_evaluation.py) verified 50,969 DS1 beats and 49,661 conventional versus 47,527 strict test beats. [Identity tests](../tests/test_subject_identity.py) cover the shared subject. | Conventional DS2 retains record 202. The strict comparison is internal. |
| SCI-002 | The [nested tests](../tests/test_calibration_integrity.py) exercise the old dependency as a negative control and perturb fixed outer folds. Synthetic package comparisons are described below. | Historical Stage B remains exploratory. |
| ENG-001, ENG-008 | [Training safety](../tests/test_training_safety.py) and [run contracts](../tests/test_reproducibility.py) cover holdout protection, invalid settings, collisions and replay tampering. | Old bundles cannot acquire verified training membership retrospectively. |
| TEST-002 | Four PyTorch tests, 19 CNN validation tests, the wheel smoke and optional SHAP passed locally. The hosted matrix covers the two operating systems. | No new neural benchmark, GPU test or hosted patient-data job. |

### Research replay

| Study | Rows | Features | Accuracy | F1 | ROC AUC | Wheel replay |
|---|---:|---:|---:|---:|---:|---|
| Cleveland logistic | 303 | 13 | 0.8415 | 0.8206 | 0.9139 | Exact |
| Cleveland nested logistic | 303 | 13 | 0.8547 | 0.8364 | 0.9201 | Exact |
| Bonn random forest | 11,500 | 21 | 0.9748 | 0.9376 | 0.9951 | Exact |

These are averages of five outer folds, rounded to four decimals. F1 uses the positive class. Cleveland treats rows as independent. The nested search used three inner folds, selecting C = 0.05 in each outer fold. Bonn groups by recording and has no person key. For each experiment the source checkout generated a fresh run and the installed package refitted it. Acceptance required equal code and population hashes, identical partition metadata and byte equality of both the summary and fold CSV. Comparing rounded values alone would be insufficient. Strict equality can fail under other numerical libraries or thread settings.

The [MIT-BIH DS1 check](../configs/research_ecg_hist_gb_ds1_cv.yaml) uses the 25-iteration uncalibrated model with automatic early stopping disabled. It includes 50,969 annotated beats, 22 people and 90 features. The five-fold means were 0.9420 accuracy, 0.7535 N/S/V macro-F1 and 0.5797 N/S/V/F macro-F1. We calculated the four-class average from the four class F1 columns. Across folds, all 75 comparisons to the [archived raw arm](ecg_calibration_nested_summary.json) agreed within 1e-12. These compare accuracy, both macro averages and three metrics per class. This verifies the base predictor. It does not repeat the nested calibration fits or the separate study selecting 75 iterations. The model uses annotated peaks and offline recording context.

The installed wheel reproduced the DS1 partitions, summary and fold CSV exactly. The source checkout was clean for both Cleveland runs. The Bonn and DS1 runs recorded local changes to packaging and documentation. All four experiments used the same package code digest. The [build record](release_validation.json) preserves these flags and the output hashes.

The [demo contracts](../src/biomed/demo.py) validated both stored bundle hashes before deserialization. Twelve synthetic EEG segments and 13 synthetic ECG beats produced finite scores with unit row sums within 1e-8. A 12-second synthetic replay emitted three EEG frames and 15 ECG candidates with no delivery before availability. This checks software behavior only. Original bundle training membership is unverified.

An additional local comparison used the [calibration smoke fixture](../scripts/eval_ecg_calibration_nested.py) at seed 42. The checkout and installed library used the same 192 synthetic rows in 12 groups, three outer and two inner folds, and the smoke settings for HistGB, logistic regression and ECG random forest. Each model returned 22 arrays. All corresponding values agreed exactly, including sample IDs, fold membership, scores and decisions. We checked subject separation at both levels. No new DS2 performance comparison or external refit was performed.

### Archived signal outcomes

We repeated the [manuscript review calculations](manuscript/README.md#internal-review-of-the-evidence) in the isolated environment with local prediction histories. The CHB-MIT arrays yielded 20 detections, 80 false alarms, 11 duplicates and a median delay of 13.5 seconds among detections. The Siena and INCART primary estimates and percentile endpoints agreed within 1e-12. This check uses stored reference matches and predictions. It does not independently verify every annotation or reproduce the original model fits. The public table checks require no local signal archive.

## Reproduce the checks

Use a fresh checkout with Python 3.12 and the development dependencies. Start in the repository root. The following PowerShell commands create two isolated environments and put the packages in a new local directory. Run each step only after the previous step succeeds. For other commits, use their commit time for the source epoch. The fixed value below identifies the recorded candidate.

```powershell
$base = "outputs/part12/" + [guid]::NewGuid().ToString()
$env:SOURCE_DATE_EPOCH = "1797800384"
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$env:LOKY_MAX_CPU_COUNT = "1"
python -m venv "$base/build-env"
python -m venv "$base/clean"
$builder = "$base/build-env/Scripts/python.exe"
$runner = "$base/clean/Scripts/python.exe"
& $builder -m pip install setuptools==84.0.0
& $builder -I -c "from setuptools.build_meta import build_sdist, build_wheel; build_sdist('$base/dist'); build_wheel('$base/dist')"
python -I scripts/check_release.py "$base/dist"
$archive = (Get-ChildItem "$base/dist/*.tar.gz").FullName
& $builder -m pip wheel --no-deps --no-build-isolation --no-index $archive -w "$base/rebuilt"
$wheel = (Get-ChildItem "$base/rebuilt/*.whl").FullName
if ((Get-FileHash $wheel).Hash -ne (Get-FileHash "$base/dist/*.whl").Hash) { throw "Wheel differs" }
& $runner -m pip install -c requirements.txt $wheel
& $runner -m pip check
& $runner -I scripts/check_release.py "$base/dist" --installed
& $runner -I scripts/check_wheel.py --parent $base
& $runner -I scripts/build_research_docs.py --check
& $runner -I scripts/build_manuscript.py --check
& $runner -m pip install -c requirements.txt "${wheel}[explain]" "shap==0.54.1"
& $runner -m pip check
& $runner -I scripts/check_wheel.py --parent $base --shap
& $runner -m pip install -r requirements-dev.txt
& $runner -m pip check
& $runner -m pytest -q -rs tests/test_subject_identity.py tests/test_training_safety.py tests/test_group_routing.py tests/test_calibration_integrity.py tests/test_reproducibility.py tests/test_demo.py tests/test_release.py tests/test_research_docs.py tests/test_manuscript.py
python -m pytest -q -rs tests/
```

Use only trusted local builds and inputs. The [package checker](../scripts/check_release.py) reads archives without extraction and compares them with the current source. It is an accidental-change check, not an authenticity guarantee. The local build writes disposable build metadata in the checkout. The [workflow](../.github/workflows/tests.yml) also tests building from a source distribution and comparing wheels within one Linux job.

Run the following from the same PowerShell session. The first two experiments use the included CSV. Run each signal experiment only if the corresponding [Bonn or MIT-BIH files](RESULTS.md#data-and-citation) are already available.

```powershell
function Compare-BiomedReplay($config, $experiment) {
    python -m biomed.pipeline "configs/$config.yaml" --output-dir "$base/original"
    if ($LASTEXITCODE) { throw "Source run failed" }
    & $runner -I -m biomed.runs "$base/original/$experiment" --replay-to "$base/replica"
    if ($LASTEXITCODE) { throw "Replay failed" }
}
Compare-BiomedReplay heart_logreg heart_logreg
Compare-BiomedReplay heart_logreg_nested heart_logreg_nested
Compare-BiomedReplay eeg_rf eeg_random_forest
Compare-BiomedReplay research_ecg_hist_gb_ds1_cv ecg_hist_gb_group_safe_ds1_cv
```

## Remaining release decisions

- Check [patient identity](ECG_STRICT.md), [nested calibration](ECG_CALIBRATION.md), [training safeguards](REPRODUCIBILITY.md) and [input limits](STREAMLIT.md) with the full suite. Real MIT-BIH population checks require local files. The hosted jobs cannot certify those counts from synthetic data.
- The [external EEG pilot](EXTERNAL_VALIDATION.md) missed all four Siena seizures. INCART classification remains weak for S in some people and imprecise for F. No clinical deployment claim is justified. See [limitations](LIMITATIONS.md) for cohort selection, historical DS2 exposure, resampling and the difference between offline inference and causal replay.
- No complete neural training, new external validation, audit of every transitive dependency or independent hardware replication was attempted. Historical runs and draft manuscript disclosures retain their original limits.
- Before promotion, review the final diff, rerun hosted checks on the exact commit, recheck integration against the current main branch and resolve any release version, distribution rights and attribution questions. Do not equate this local candidate with a tagged or published distribution.
