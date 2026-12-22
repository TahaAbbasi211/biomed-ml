# biomed-ml

[![Tests on the default branch](https://github.com/TahaAbbasi211/biomed-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/TahaAbbasi211/biomed-ml/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-132D48)
[![MIT license](https://img.shields.io/badge/License-MIT-00766F)](LICENSE)

**Biomedical signal research in Python** · EEG seizure detection, ECG beat classification and tabular heart disease benchmarks.

[Documentation](docs/README.md) · [Research results](docs/RESULTS.md) · [Model cards](#model-cards) · [Quick start](#quick-start) · [Signal explorer](docs/STREAMLIT.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Limitations](docs/LIMITATIONS.md)

[Read the draft manuscript](docs/manuscript/ARTICLE.md) or [reconstruct its tables](docs/manuscript/README.md) from aggregate reports. The paper describes two retrospective external pilots and has not undergone peer review.

How well does a model work for a new patient or a different acquisition system? This framework tracks when signal samples become available and measures errors at the level of beats, seizures and people.

> **Research and education only.** The models lack prospective clinical validation. Do not use the scores for diagnosis, monitoring, triage or treatment.

## Performance at a new site

The EEG alarm rule **missed all four seizures in the Siena pilot**. On ECG, the pooled score hid substantial differences between patients.

<!-- results:transport -->

| Endpoint | Development | External pilot |
| --- | ---: | ---: |
| EEG · detected seizures | CHB-MIT · **20/21** | Siena · **0/4** |
| EEG · false alarms/h | 2.733 | 0.962 |
| ECG · pooled four-class macro-F1 | MIT-BIH DS1 · **0.4483** | INCART · **0.5459** |

<!-- /results -->

Development used leave-one-patient-out evaluation. For the [external pilot](docs/EXTERNAL_VALIDATION.md), the models were refitted on source data and frozen before scoring four seizure-bearing Siena files and one half-hour excerpt from each of 32 INCART Holters. Alarm rates use all scored hours. Case mix and exposure differ, so a lower rate with zero detections gives no evidence of improved monitoring.

On INCART, the ECG pipeline identified **68.5% of supraventricular beats** when pooling all beats. Giving each of the 18 people with this class equal weight reduced mean recall to **26.8%**. Both measures count missed beats as errors.

![INCART recall by class. Supraventricular recall falls from 68.5% pooled to 26.8% with equal patient weights.](docs/incart_recall.png)

[Values and uncertainty](docs/RESULTS.md#ecg-with-beat-detection) · [Failure analysis](docs/EXTERNAL_REVIEW.md) · [Patient-level statistics](docs/PATIENT_STATISTICS.md)

## Model cards

| Study | Evaluation | Evidence |
|---|---|---|
| [Bonn EEG](docs/model_card_eeg.md) | Ictal segments in held-out recordings | [Intracranial controls](docs/EEG.md) |
| [CHB-MIT → Siena](docs/model_card_chbmit.md) | Seizures detected and false alarms per hour | [Alarm trade-offs](docs/RESULTS.md#eeg-event-detection) |
| [MIT-BIH → INCART](docs/model_card_ecg.md) | Annotated beats offline, detected beats in replay | [Strict split](docs/ECG_STRICT.md) · [Calibration](docs/ECG_CALIBRATION.md) · [Holdout](docs/ECG_HOLDOUT.md) |
| [Cleveland](docs/model_card_heart.md) | Secondary tabular benchmark on 13 fields, rows assumed independent | [Nested CV and replay](docs/REPRODUCIBILITY.md) |

A recording defines the context for filters, rhythm statistics and templates. A subject defines the split when identity is known. A sample ID aligns predictions across protocols. For MIT-BIH, records 201 and 202 belong to one person. Conventional DS2 includes 202. DS2_STRICT excludes it and remains an internal comparison.

## Quick start

For [v0.2.1](https://github.com/TahaAbbasi211/biomed-ml/releases/tag/v0.2.1), download the wheel for the library and CLI. For the demo, Cleveland example, notebooks and full test suite, use a Git clone. The source archives omit the example data, fitted bundles, notebooks and selected signal images. See the [release notes](docs/releases/v0.2.1.md).

Run these commands from the repository root in an active Python 3.12 virtual environment. The [test workflow](.github/workflows/tests.yml) covers Windows and Linux.

Use the [release validation guide](docs/RELEASE_VALIDATION.md) to check a local build. The wheel and source distribution contain the Python library and command-line tools. The app, experiments, data, demonstration models and test suite require the full checkout.

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt -e .
python scripts/health_check.py
python -m pytest -q -rs tests/
python -m streamlit run app/streamlit_app.py
```

The [explorer](docs/STREAMLIT.md) starts with synthetic examples. Offline mode scores complete inputs with two pinned demo bundles. Their original training membership remains unverified. Causal replay displays feature timing and warm-up on synthetic signals. Local browsing is disabled by default. Keep identifiable data out of uploads.

<details>
<summary>Preview the offline explorer</summary>

![Synthetic single-channel EEG in the Streamlit explorer](docs/streamlit_explorer.png)

</details>

### Reproduce a run without signal downloads

The Git checkout includes the Cleveland CSV. This PowerShell example creates two fresh directories and checks replay against the original run.

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$base = "outputs/heart/" + [guid]::NewGuid().ToString()
python -m biomed.pipeline configs/heart_logreg.yaml --output-dir "$base/original"
python -m biomed.runs "$base/original/heart_logreg" --replay-to "$base/replica"
```

New pipeline runs save configuration, population and fold digests alongside the scores. Historical studies have [separate protocols and aggregate reports](docs/RESULTS.md). Use `python scripts/build_research_docs.py --check` to verify the generated tables and figures without training.

## How to explore the code

| Layer | Entry points | What to check |
|---|---|---|
| Data | [Loaders](src/biomed/datasets/) · [Metadata](src/biomed/data.py) | Units, montage, labels, recording and subject identity |
| Models | [Features](src/biomed/features/) · [Estimators](src/biomed/models/) · [YAML](configs/) | Fold-local fitting, probability order, decision weights |
| Evaluation | [Pipeline](src/biomed/pipeline.py) · [Evaluation](src/biomed/evaluation/) · [Study scripts](scripts/) | Split policy, sample alignment, thresholds, resampling unit |
| Signal timing | [Causal replay](docs/CAUSAL_SIGNALS.md) · [Stress tests](docs/CAUSAL_REVIEW.md) | Available samples, reset behavior and buffering |
| Insights | [Permutation scores](docs/explain_summary.json) · [Limits](docs/LIMITATIONS.md) | Correlated features and population shift |

Add experiments under `configs/`. Register loaders and feature factories in the pipeline and estimator factories in [sklearn_models.py](src/biomed/models/sklearn_models.py). Declare learned feature state and test membership inside each fitting partition. Optional extras are `python -m pip install -e ".[dl]"` for PyTorch and `python -m pip install -e ".[explain]"` for SHAP.

## Data and citation

The [MIT license](LICENSE) covers the code. Consult the [dataset references and access notes](docs/RESULTS.md#data-and-citation) for source-specific terms and credit. The raw EEG and ECG collections are separate downloads. [Research history](docs/history/IMPLEMENTATION_PROGRESS.md) records the audit, corrections and open work.

The Cleveland example adapts [Heart Disease](https://doi.org/10.24432/C52P4X) by A. Janosi, W. Steinbrunn, M. Pfisterer and R. Detrano (1989), UCI Machine Learning Repository, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is supplied as a CSV with a binary target. The original conversion history is incomplete. See the [distribution and attribution notes](docs/DISTRIBUTION.md) for all six data sources and the limits on reusing demonstrations.
