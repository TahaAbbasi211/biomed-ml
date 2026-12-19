# Part 7 · Transport to independent EEG and ECG cohorts

[Locked pilot protocol](EXTERNAL_PROTOCOL.md) · [Aggregate results](external_validation_summary.json) · [Source comparisons](PATIENT_STATISTICS.md) · [Failure analysis](EXTERNAL_REVIEW.md)

**The EEG model missed all four Siena seizures.** The ECG model retained
moderate pooled performance but classified fusion beats poorly and missed
all supraventricular beats in eight of the 18 people with that class.
Keep both systems in research use. This pilot supplies no clinical validation.

The [replication and error review](EXTERNAL_REVIEW.md) reproduced all
stored predictions, examined score separation around seizures and
separated localization errors from S and F classification failures.
Its secondary confidence check found severe errors on high-scoring F calls.

## Results on independent acquisitions

| Endpoint | Development pooled | External pooled (nominal 95%) | External patient mean (nominal 95%) |
|---|---:|---:|---:|
| EEG event sensitivity | 20/21 | 0/4 | 0/4 |
| EEG false alarms/h | 2.733 | .962 (0–2.571) | .733 (0–2.200) |
| ECG four-class macro-F1 | .4483 | .5459 (.4253–.6245) | .4233 (.3825–.4623) |
| ECG ventricular recall | 62.04% | 62.71% (44.87–82.24%) | 67.82% (56.99–78.35%) |

Development values are the adaptive EEG tree and lower-gate ECG argmax
from Part 6. Every external primary estimate used 20,000 valid whole-person
draws. Intervals describe fixed predictions and omit refitting variability.
The [small-cohort review](STATISTICAL_REVIEW.md) documents undercoverage.

### Siena

Of 41 EDFs in 14 folders, the size rule retained four files from four
people and excluded 37 files. The four files span 15,041 seconds. We
removed 60 seconds beyond the declared recording ends and five seconds
of incomplete final frames. The remaining 3,744 windows cover 4.16 hours.
There were four misses and four false alarms, all false alarms in one
patient. Warnings occupied 16 seconds (0.107%). Detection latency is
undefined. The exact-duration check contained one seizure and no alarms.
All files had seizures. A daily rate in the summary is only arithmetic
extrapolation. This sample cannot establish an all-day alarm burden.

The sensitivity bootstrap collapses to [0, 0] because there are no hits
to resample. As an illustrative post hoc check only, one event per person
under independent, equal-probability Bernoulli sampling gives a two-sided
95% Clopper–Pearson interval of 0–60.24%. The selection rule and clinical
heterogeneity limit that interpretation.

**Post hoc failure analysis.** None of 63 decision boundaries within the
annotated events reached the raw .50 gate (maximum .4910). The additional
past-score and persistence rules alone cannot explain the misses.
The mean standardized decile distance was .715 across 52 features. The
largest difference involved the spatial line-length ratio (4.50 source
IQRs). Age, acquisition, artifact burden, montage and timing differences
are hypotheses. The observed shifts do not isolate a cause.

### INCART

The 32 recordings span 16 hours. Five negative-time beats were outside
the recorded signal. Among 79,329 in-range references, 76,810 matched
78,568 candidates, leaving 2,519 misses and 1,758 extras. Detection
sensitivity was 96.82% and precision 97.76%. Five Q and eight n labels
counted only toward detection. The four-class table covers 79,316
references plus all extra candidates. Three-class N/S/V macro-F1 was
.7017. Calibration on 76,799 matched in-scope candidates yielded summed
multiclass Brier .1303, log loss .6855 and ten-bin confidence ECE .0446.

| Class | Beats | People with support | Precision | Recall | F1 | Mean patient recall |
|---|---:|---:|---:|---:|---:|---:|
| N | 68,909 | 32 | .9466 | .9361 | .9413 | .9324 |
| S | 997 | 18 | .3552 | .6851 | .4678 | .2679 |
| V | 9,256 | 31 | .7818 | .6271 | .6959 | .6782 |
| F | 154 | 10 | .0449 | .3117 | .0786 | .2156 |

One patient supplied 591 of 997 S beats. Six of ten people with F beats
had no correct F predictions. Undefined recall is omitted from its own
patient mean. Empty class F1 contributes zero to fixed-vocabulary macro-F1.
The mean standardized decile distance was .350 over 47 usable descriptors.
One descriptor had zero source IQR. These observations motivate independent
replication before interpreting the higher pooled F1 as an improvement.

## Why these cohorts?

| Candidate | Compatibility and decision |
|---|---|
| [Siena Scalp EEG 1.0.0](https://physionet.org/content/siena-scalp-eeg/1.0.0/) | Adult Italian scalp EEG, 512 Hz, explicit recording and event clocks. Reconstruct the 18 bipolar inputs and evaluate event detection on contiguous recordings. |
| [Helsinki neonatal EEG](https://www.nature.com/articles/sdata201939) | Expert seizure labels are relevant, but neonatal intensive care would require a distinct age-specific study and annotation policy. Deferred. |
| [EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/) | Movement and rest labels cannot establish seizure sensitivity or reliable negative monitoring time. Excluded. |
| [St Petersburg INCART 1.0.0](https://physionet.org/content/incartdb/1.0.0/) | Standard lead II, 257 Hz, reviewed beat classes and source Holter numbers. The shared acquisition permits multiple excerpts per person. Use one fixed excerpt each. |
| [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) | Its short ECGs have recording-level statements. The published task cannot directly verify beat localization and classification. Excluded. |
| [Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/) | Relevant ectopy enrichment. Independence from MIT-BIH at the acquisition and individual level would need a separate audit. Deferred. |

The source data come from [Children's Hospital Boston](https://physionet.org/content/chbmit/1.0.0/)
and [Beth Israel Hospital](https://physionet.org/content/mitdb/1.0.0/).
Siena and St Petersburg represent different institutions and acquisition
systems. The public records provide no common cross-site identity key.
The pilot checks source file hashes, local subject assignments, target
file hashes, target membership and repeated keys. Those checks cannot
exclude an unrecorded cross-site identity. Preserve this distinction in
any later manuscript.

## What was locked

The classifiers use the Part 5 training recipes on the entire eligible
source population. Each source supplies one model, held fixed throughout
external replay. Part 5 reported out-of-fold development predictions
from smaller fits. Direct differences therefore combine population, sensor,
annotation and training-composition changes. No target signal determines
a fitted parameter. No target label determines a threshold. The EEG
decision rule and ECG feature templates update from the preceding signal
within a recording. Histories reset at file boundaries.

Target files are verified against the upstream SHA-256 manifests. The
protocol includes pre-fit corrections from annotation screening. All
32 INCART headers must agree with the official patient index. ECG uses
standard II in the source model's MLII input slot. This proxy changes
electrode geometry. A 257 Hz record yields 647,999 points on the 360 Hz
grid up to the final observed sample. Reference matching uses the source
150 ms tolerance. PhysioNet describes manual correction of beat labels,
with potential timing errors in the automatically assigned locations.
Detector misses and extra candidates enter the end-to-end confusion table.
Its first four rows and columns are N, S, V, F. Row five contains extras
and column five contains missed references. Calibration is conditional
on matched classifiable beats.

Siena electrodes are calibrated independently before bipolar subtraction.
At index five the lists use "1" and the EDF uses O1. Require both the
listed position and the physical electrode label. Keep the 31/512 s
additional filter delay on the acquisition clock. The study treats the
text and EDF start times as aligned. The 20 s end discrepancy in three
files remains unexplained. Cropping bounds exposure but cannot prove
event timing. An alarm is a new onset on the second consecutive positive
frame, inside a half-open event interval for a hit. Uninterrupted prior
warnings do not count as new detections. Latency is conditional on hits.

The shift diagnostic averages absolute differences of the nine interior
deciles, scaled by the source interquartile range. It compares eligible
training rows to all target frames or candidates. Exclude features with
near-zero source IQR and report the count. Changes can reflect class
mix and eligibility as well as acquisition. The scale depends on the
feature set and has no clinical threshold.

## Reproduction

Use the repository Python environment and local source archives from
[Part 5](GENERALIZATION.md). The optional fetch commands request only
the specified public pilot files, about 0.94 GB together. They verify
existing files and resume incomplete fixed-size transfers. Inputs,
per-person results and prediction arrays remain under ignored outputs.
Run each evaluation in a fresh output directory.

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$p = "outputs/part7/" + [guid]::NewGuid().ToString()
python scripts/fetch_external_pilot.py --root $p --dataset inc
python scripts/fetch_external_pilot.py --root $p --dataset siena
python scripts/eval_external_pilot.py ecg --root $p --output "$p/ecg"
python scripts/eval_external_pilot.py eeg --root $p --pilot outputs/part2/pilot-1797696565477 --quality outputs/part2/qc-1797706515644/result --snapshot outputs/part5/run-1797714807415/part4_grid --output "$p/eeg"
python scripts/report_external_pilot.py --root $p
python -m pytest -q -rs tests/test_external.py
```

The final command before pytest checks saved timelines and confusion
tables and writes the combined aggregate report. The initial local run
used ranged HTTPS for EDF and complete WFDB files, then rechecked both
inventories with the fetch CLI. Python 3.12.10 used one computational
thread. EEG took 56.50 seconds including the refit on 26,231 eligible
frames. ECG took 113.02 seconds including the refit on 50,357 eligible
candidates. Both timings exclude transfer and post hoc checks.

Independent checks reconstructed all scored bipolar samples from EDF
digital values, the physical II lead for all 32 records, warning onsets,
ordered beat matching, the 32 individual confusion tables and the eight
primary bootstrap intervals. They reproduced the reported measurements.
The two local summary files are aggregate reports. Timings, parent commit
and working-tree state describe the run. The two patient files and NPZ
files must remain local. Never select a new decision policy on this
pilot and then report the same patients as untouched validation.

## Data attribution

Siena Scalp EEG Database v1.0.0, P. Detti (2020),
[PhysioNet](https://doi.org/10.13026/5d4a-j060), CC BY 4.0.
See [Detti, Vatti and Zabalo Manrique de Lara, Processes 2020](https://doi.org/10.3390/pr8070846).
The St Petersburg Institute of Cardiological Technics contributed the
[INCART database](https://physionet.org/content/incartdb/1.0.0/) under
the Open Data Commons Attribution License v1.0. Both datasets are
distributed by [PhysioNet](https://physionet.org/). This study reports
derived aggregate measurements only. The original waveforms remain
unchanged.
