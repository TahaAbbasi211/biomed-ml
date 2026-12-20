# Part 1C.1 · ECG prediction and protocol integrity

The [paired DS1 analysis](ECG_DS1_PAIRED.md) and [classical holdouts](ECG_HOLDOUT.md)
use the same statistical protocol as Part 1C. These changes check inputs
and execution state. The original reports and decision rules remain archived.

## Trust boundary for predictions

The review demonstrated that moving predictions between patients within
the same true class and outer fold can preserve every pooled confusion
matrix while changing a paired interval. A sample-ID digest alone cannot
detect this error.

New nested and holdout runs hash the exact NPZ payload when writing it.
This covers array names, shapes, dtypes, order and values, including the
identity columns and all probability and decision arrays. The nested files
also include fold membership and inner OOF rows. A versioned manifest binds
each filename and digest to the canonical JSON summary. It is written under
`<output parent>/manifests/<run name>.json`, separately from the run directory.

**Keep the printed manifest SHA-256 with the independent experiment record.**
Preserve the manifest directory when moving a run. Repacking or renaming
archives can invalidate verification. A digest taken from an unverified
replacement file cannot establish which bytes the original run produced.
Keep individual predictions and patient tables local.

The three historical DS1 files predate generation-time manifests. Their
default reference values come from the matching local Part 1C DS1 analyses,
recorded before the negative controls. These values establish continuity
from those checks onward. They cannot retroactively certify the original
fit, its inputs or the absence of earlier mistakes. The original raw
probabilities and beat identities are still required for reproduction.

Consumers verify the compressed bytes before loading arrays. The plotter,
paired analysis and holdout training use the same audit routine. Subsequent
calculations consume the verified, read-only arrays without reopening the
file. Every rule must reference its intended probability source. Only
`proba_raw` can train the final maps. The sigmoid decision rules share
`proba_sigmoid` during the DS1 audit.

## Reproduction

For the original DS1 archive, the existing commands select the historical
digests automatically. The second command trains four fixed models and
accesses DS2 only after checking the frozen state.

```powershell
python scripts/eval_ecg_ds1_paired.py --run outputs/part1b/20261218T191415114982Z
python scripts/eval_ecg_locked.py --run outputs/part1b/20261218T191415114982Z
```

For a newly generated DS1 run, pass its independently retained digest as
`--manifest-sha256` to either command or to
`scripts/plot_ecg_calibration_nested.py`. The two Part 1C comparisons still
require agreement with the reviewed Part 1B settings and results. A new
manifest cannot authorize changed scientific settings. Preserve numerical
differences as separate experiments.

For a quick synthetic check and the focused regression suite:

```powershell
python scripts/eval_ecg_calibration_nested.py --smoke --models hist_gb logreg rf --seed 42
python -m pytest -q -rs tests/test_ecg_integrity.py tests/test_ecg_locked.py tests/test_ecg_paired.py
```

## Checks before DS2 loading and scoring

The training lock records the DS1 identity and target order, model types,
pipeline steps, scaler settings, learned state, maps, class weights for
decisions, probability sources and contrasts. The live objects must match
the saved snapshot before any DS2 access. The fitted-state digest uses
in-memory serialization only. The check never loads model pickles and
only compares state within the same process. It is not a portable model
identifier across software versions or independent refits.

Scoring requires a one-dimensional boolean mask with one entry per beat
and at least one selected row. Integer vectors can repeat rows via NumPy
indexing, so they are rejected. Targets, groups, probability matrices
and predictions must cover the full population before selection. Paired
resampling still requires at least two subjects.

These controls detect drift relative to retained references. They cannot
validate a generating algorithm solely from its outputs. Conventional
patient overlap, historical DS2 design exposure, class concentration and
fixed-prediction uncertainty remain as described in the original protocol.
