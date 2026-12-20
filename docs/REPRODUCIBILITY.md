# Part 8 · Reproducing an experiment

This contract covers new runs of `biomed.pipeline`. The specialist study
scripts in Parts 1–7 retain their own frozen protocols and archive formats.
No historical score or model has been migrated.

## Run and repeat

Use a fresh parent directory in the checkout. The Heart example uses the
existing Cleveland CSV. No signal download is necessary.

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$base = "outputs/part8/" + [guid]::NewGuid().ToString()
python -m biomed.pipeline configs/heart_logreg.yaml --output-dir "$base/original"
python -m biomed.runs "$base/original/heart_logreg"
python -m biomed.runs "$base/original/heart_logreg" --replay-to "$base/replica"
python -m biomed.compare --output-dir "$base/replica"
```

The installed entry points are `biomed-run`, `biomed-verify` and
`biomed-train`. The first two correspond to the pipeline and runs modules.
For standalone installations, supply the data location explicitly in
`dataset.params.path` (Heart) or `dataset.params.root` (signals). The
wheel contains Python modules only. Default data locations assume a
source checkout.

### What gets verified

- Each experiment owns one new directory under its output root. A
  conflicting name fails before data loading. The legacy
  `require_new_output` flag remains accepted. All new saves enforce
  exclusivity, including when that flag is false.
- The writer stages files in a sibling temporary directory, writes strict
  JSON, then renames the complete directory. A failed replay leaves the
  original intact. The comparison command skips staging directories and
  checks new manifests. A missing summary in a run with a manifest and
  configuration fails comparison. Historical summaries remain readable without
  retrospective provenance.
- `manifest.json` records UTC time, package code digest, available Git
  metadata, Python and library versions, platform, ordered population
  digest and fold membership hashes. It binds `config.json`,
  `summary.json` and `folds.csv` by SHA-256. These checks detect accidental
  changes. They provide no authentication against a party able to edit
  the manifest. Use only trusted local configurations, caches and bundles.
- The population hash includes the loaded inputs, raw labels and groups.
  MIT-BIH adds subject and sample identities. Partition hashes identify
  ordered outer row indices relative to that population. Feature dimensions
  describe each actual post-extraction input before sklearn preprocessing.
  A waveform input includes channel names, signal shape, auxiliary names,
  auxiliary width and total scalar count. An 18 × 512 input has 9,216
  values. A 4 × 200 input with 15 auxiliaries has 815.
- Verification without replay checks the saved files and requires
  source and environment metadata, a UTC timestamp and a code digest.
  It cannot independently establish whether the recorded environment
  was actually used. Replay also
  requires identical package code, loaded population, outer partitions,
  summary bytes and fold CSV bytes. It reruns model fitting. Differences
  in floating-point libraries, threads or random execution can cause a
  strict replay to fail. Agreement of reported metrics does not imply
  identical unarchived individual predictions.
- Recovery requires the original inputs at the recorded locations and
  compatible dependencies. The private config preserves explicit options
  and resolves built-in dataset paths locally. Mappings with numeric keys
  such as class weights use tagged key-value pairs in the snapshot so
  JSON decoding preserves the class labels. Omitted defaults come from
  the identified source. A run directory can include absolute paths,
  record IDs and split details. **Keep the whole directory private.**
  Share separately reviewed aggregate reports only.

### Configuration and fitting

The safe YAML loader rejects duplicate mapping keys. The configuration
validator checks component structure, option names, evaluation-specific
fields, seeds, repetition counts, label lists, weight compatibility and
portable output names. Component constructors and fit routines check their
own parameters. All repository YAML files are constructed in the tests.
The experiment API requires grouped signal evaluation. The low-level
ungrouped CV interface remains available for explicit methodology studies.
Runtime group checks stay active under optimized Python. Explicit holdouts
reject partially missing or duplicate requested groups. The partition
helper requires aligned boolean masks, disjoint recordings and exactly
the subject intersection recorded by the protocol. The conventional
MIT-BIH record split still discloses the shared subject. The strict split
retains its original patient checks.

Model export accepts fixed configurations. An ECG export uses DS1 or the
specified validated ECG training split. Other holdouts and nested selection
procedures require a separate training configuration. A temporary bundle is
published with a no-replacement hard link on a compatible filesystem.
The input digest covers only training rows. Historical bundles keep their
original provenance status.

## Cache and ingestion boundaries

MIT-BIH cache v4 and CHB-MIT cache v3 bind ordered input names and byte
digests, root identity, preprocessing options, loader code and decoding
library versions. The readers verify array checksums, schema and alignment
with pickle disabled. Same-size changes with preserved timestamps invalidate
the cache. Assume source files remain stable during a run. Content hashing
costs a sequential read on each lookup.

Legacy caches remain untouched. If a matching MIT-BIH v2 file exists the
loader can regenerate beat positions in memory without saving another
waveform cache. A new cache write is skipped when array storage exceeds
512 MiB or would leave less than 256 MiB free before compression. These
are admission limits per write, not a global quota. Concurrent writers
cannot replace an existing entry. An unsupported hard link skips cache
publication. Monitor cumulative disk usage. The legacy CHB-MIT window
loader still materializes the chosen population. Use the bounded Part 2
and Part 4 paths for continuous studies.

The MIT-BIH reader requires 360 Hz, mV and distinct named leads. The
explicit secondary role prefers V1 and otherwise selects an unused lead.
The actual lead assignment is retained on cache hits. Strict EEG loading
checks scales, units and duplicate signal consistency. The general
`read_edf` convenience function retains its historical first-match behavior.

The upload adapter reads at most 2 MiB plus one sentinel byte. Parsers
accept at most 200,000 values with 64 characters per token. The demo
checks flat segments and excessive magnitude before scoring. The 1e12
guard is a numerical bound without clinical meaning. The text format
cannot verify acquisition rate, units or patient identity. Application
read limits do not bound upstream HTTP buffering.

## Packaging and CI

Use Python 3.12 and the repository constraints for the tested direct
dependencies. Package metadata declares minimum versions. The constraints
do not pin every transitive library. The following example uses a fresh
environment, the checkout as a build input and an isolated interpreter for
the smoke checks.

```powershell
$build = "outputs/part8/" + [guid]::NewGuid().ToString()
python -m venv "$build/venv"
$py = "$build/venv/Scripts/python.exe"
& $py -m pip wheel --no-deps . -w "$build/dist"
$wheel = (Get-ChildItem "$build/dist/biomed-*.whl").FullName
& $py -m pip install -c requirements.txt $wheel
& $py -m pip check
& $py -I scripts/check_wheel.py --parent $build
& $py -m pip install -c requirements.txt "${wheel}[explain]" shap==0.54.1
& $py -m pip check
& $py -I scripts/check_wheel.py --parent $build --shap
python -m pytest -q -rs tests/
```

The smoke program imports every package module, creates synthetic Heart rows in a temporary working
directory, runs three folds, verifies and replays the output, trains and
loads a demo bundle, and checks probability mass. The SHAP option requires
a real finite, nonzero TreeSHAP result. The workflow adds a Windows and
Linux test matrix, a clean Linux wheel job and an explicit CPU PyTorch
job that fails on skipped CNN tests. Hosted status requires a workflow
run on the reviewed commit.

## Local verification

Windows, Python 3.12.10, one computational thread. The clean core
environment installed the wheel with its declared dependencies and no
PyTorch, Streamlit or SHAP. A second environment exercised SHAP 0.54.1.
Both passed dependency checks and the CLI smoke. The project environment
ran all 617 earlier tests plus 66 new regression cases. Its existing
editable distribution metadata still reports 0.1.0 until reinstallation.
The tested wheel reports 0.2.0. All 66 package source files matched.
Local read-only checks covered the 18 requested EEG channels in 20 EDF
files and the sampling rate, units and dual-lead assignments in 44
non-paced ECG headers. These checks do not measure predictive performance.

| Cleveland evaluation | Mean accuracy | Mean F1 | Mean ROC AUC | Wheel replay |
|---|---:|---:|---:|---|
| Logistic regression | .8415 | .8206 | .9139 | Exact |
| Nested logistic regression | .8547 | .8364 | .9201 | Exact |

The source checkout generated the originals. The isolated wheel reproduced
both five-fold reports, including the nested bootstrap summary. The six
candidate C values and all training settings came from the existing YAML.
These are reproducibility checks on development data.
