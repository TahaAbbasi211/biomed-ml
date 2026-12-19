# CHB-MIT pilot quality and annotation review

[Part 2 inventory and frozen pilot](CHBMIT_INVENTORY.md) · [Historical window benchmark](CHBMIT.md)

The local pilot contains 30 recordings from ten subjects. This step checks raw EEG,
reconciles annotation sources and indexes complete windows for future offline
evaluation. It preserves all windows, including 115 guard windows. It does not
fit models, remove artifacts or evaluate alarms. See the [raw trace comparisons
and exclusion policy](CHBMIT_ARTIFACTS.md) for the next step.

## Reproduce

Use the original EDF tree, the frozen background directory, the pinned metadata
and a completed pilot extraction. Keep a trusted copy of the extraction summary
digest when the pilot is produced. The summary includes runtime, so the digest
changes between runs. Comparing a file to a digest calculated from the same
untrusted copy cannot establish provenance.

```powershell
$pilot = 'outputs/part2/example'
$out = 'outputs/part2/quality-example'
$digest = (Get-FileHash "$pilot/features/summary.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python scripts/quality_chbmit.py --metadata outputs/audit/part0_20261218 --pilot $pilot --summary-sha256 $digest --output $out --fetch-annotations
python scripts/plot_chbmit_quality.py $out
python -m pytest -q -rs tests/test_chbmit_quality.py tests/test_chbmit.py
```

Only the explicit fetch option accesses PhysioNet. Omit it for an offline rerun
with verified files in `outputs/part2/annotations-v1/`. It requests 20 positive
pilot annotations and two additional annotations to examine discrepancies.
The 22 files totaled 1,220 bytes. Existing files must match the pinned release
hashes. No additional EDF is needed. Use a fresh output directory for each run.
Require `quality.json` before consuming a run and keep an independent digest.
Local files contain recording-level details and remain outside Git.

## Evidence for event timing

The [PhysioNet release description](https://physionet.org/content/chbmit/1.0.0/)
defines opening and closing seizure markers and recording-relative summary times.
We use the actual `.edf.seizures` names from the
[checksum index](https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt).
Each WFDB marker pair must be ordered, positive in duration, non-overlapping,
within its EDF and identical at both endpoints to the summary seconds times 256.
A missing positive sidecar or even a one-sample discrepancy blocks completion.

All 42 boundaries for 21 events matched exactly, totaling 1,452 seconds.
The ten remaining files have an explicit zero count, no entry in the positive
list and no expected or local sidecar. These are declared zeros. Agreement
within a release provides no independent clinical adjudication.

Two sidecars were reviewed outside the cohort. The chb07 recording 19 sidecar
agrees with its summary at 13,688–13,831 seconds. The positive list instead
names recording 18. Both stay quarantined. For chb09 recording 08, the two
pairs match 2,951–3,030 and 9,196–9,267 seconds in textual order despite the
incorrect event number. No corresponding EDF was checked for these two cases.
The ten missing chb24 summary entries also remain unresolved.

## Engineering screens

Run on the original 18 channels at 256 Hz in microvolts before filtering,
resampling or negative sampling. Rules are fixed exploratory prompts.
They use no labels, calibration cohort or fitted patient statistic.
There is no validated artifact ground truth in this review.

| Bit | Signal check | Full windows with at least one affected channel |
|---:|---|---:|
| 1 | At least 256 consecutive identical samples, including runs across window edges | 66 |
| 2 | Reaches either EDF physical limit within 0.001 µV or goes beyond it | 1,196 |
| 4 | Peak-to-peak range at least 1,000 µV | 2,701 |
| 8 | Absolute change between adjacent samples at least 200 µV, assigned to the later sample | 6,679 |
| 16 | At least 50% of 1–100 Hz spectral power in 59–61 Hz with standard deviation at least 10 µV | 90 |

The line-power calculation uses squared FFT magnitudes of each demeaned,
Hann-tapered four-second window and inclusive bin endpoints. Several checks
can fire together. A rail flag includes excursions beyond the declared EDF range. It cannot establish hardware saturation. These
rules do not diagnose movement, muscle, ocular or hardware artifacts.
The raw digital EDF values were used in a separate calculation that reproduced
all five flags on all 474,228 channel-window pairs.

| Pilot label | Windows | Any flag | Percentage |
|---|---:|---:|---:|
| Background | 25,864 | 6,763 | 26.15% |
| Ictal | 367 | 306 | 83.38% |
| Guard | 115 | 49 | 42.61% |
| Total | 26,346 | 7,118 | 27.02% |

Twenty of 21 events intersect a flagged window. Dropping every flagged row
would leave only 61 ictal windows. Use these flags for review and prespecified
sensitivity analyses. Do not select exclusions or tune a detector using this
label breakdown. Flag counts are descriptive and correlated within subjects.

Review priorities include the first 2,648 seconds of chb02 recording 16+
and the last 176 seconds of chb08 recording 05. Every complete window in the
first interval had step flags on at least ten channels. Every complete window
in the second had rail hits on at least ten channels. Neither interval overlaps
an annotated seizure. In contrast, a 16-second run of windows with flat flags
on at least ten channels at 336–352 seconds in chb19 recording 28 lies entirely
inside an event. Review raw traces and electrode context before attribution.

## Timeline contract

- Group splits by subject. Treat each recording as its own segment and reset
  state at its onset. Sort within case by the EDF header clock, keep only
  relative times and never align separate cases by their relative origins.
- Each four-second row contains 1,024 original samples. Intervals use
  inclusive starts and exclusive ends. Join the quality and feature archives
  by recording path and matching start sample. Check the stored SHA-256
  digests, subject key, row count and ordering before using scores.
- `start_sample` and `end_sample` are record-relative. `case_start_sample`
  includes elapsed gaps since the first local recording of that case.
  `events` contains the exact record-relative marker pairs. `ictal_samples`
  measures overlap independently of the historical two-second rule.
- The 18-column matrices `flags`, `span_uv`, `max_step_uv`, `std_uv` and
  `line_fraction` follow the ordered channels in the report. Guard labels
  remain -1 for compatibility. Neither flags nor labels gate inference.
  Keep all rows on the time axis. Never treat a guard as an extra class
  or a negative training example.
- Summed file duration is 105,396 seconds. Full windows cover 105,384 seconds
  (29 h 16 min 24 s). Twelve trailing seconds have no feature row or separate
  QC window and contain zero annotated seizure samples. Twenty between-file
  gaps total 973,578 seconds across cases. No gap or partial tail contributes
  scored time. The ten timelines are discontinuous.
- The historical feature pipeline uses zero-phase filtering. This index
  supports retrospective analysis only. Event matching, alarm thresholds,
  guard handling in event scoring, latency and false alarm rates remain
  deferred to Part 3. No prospective or external validation is claimed.
