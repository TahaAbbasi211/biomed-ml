# CHB-MIT expansion inventory

Part 2 begins with an offline check of the [CHB-MIT 1.0.0 release](https://physionet.org/content/chbmit/1.0.0/).
The historical [sampled-window benchmark](CHBMIT.md) remains a separate experiment.
The first inventory predates the [controlled background pilot](#controlled-background-pilot).
The pilot keeps new recordings separate from the historical data tree.
The subsequent [signal quality and timing review](CHBMIT_QUALITY.md) verifies
the positive event sidecars and prepares a local chronological index.
The [artifact review](CHBMIT_ARTIFACTS.md) records the final pilot policy.

## Reproduce the inventory

Use an existing data tree with case subdirectories and an offline metadata
directory containing [SHA256SUMS.txt](https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt),
[RECORDS](https://physionet.org/files/chbmit/1.0.0/RECORDS),
[RECORDS-WITH-SEIZURES](https://physionet.org/files/chbmit/1.0.0/RECORDS-WITH-SEIZURES)
and any case summaries absent from the data tree. The original audit directory
layout also works. The three top-level files can have a `chbmit_1.0.0_` prefix.
Summaries may be flat or under their case directory. No network access is needed.

```bash
python scripts/inventory_chbmit.py --root data/chbmit --metadata outputs/audit/part0_20261218 --output outputs/part2/first-pass/inventory.json
python -m pytest -q -rs tests/test_chbmit.py
```

Choose a fresh output path on each run. Keep the detailed inventory local.
The script checks the exact checksum index against the stored SHA-256 digest
`f1698efeb9fef887e55cedf6eda13386d9a888db663aec48b2aa194b7b753d2b`.
This pins the metadata snapshot used for comparison. Missing or altered
metadata and extra EDF paths stop inventory generation. An issue in a local
recording produces a nonzero exit after saving the report.

## Reconciliation

The schema v1 inventory has 686 release rows, 24 case directories and 23 subject
keys. Both `chb01` and `chb21` use the subject key `chb01`. Case paths,
recordings, signal processing and timelines stay separate.

| Annotation evidence | Release | Local | Missing EDF |
|---|---:|---:|---:|
| Declared zero and consistent lists | 534 | 0 | 534 |
| Declared seizures and consistent lists | 139 | 20 | 119 |
| Unknown or conflicting | 13 | 0 | 13 |
| Total | 686 | 20 | 666 |

The original audit counted declarations. This inventory also checks agreement
across sources and the order and numbering of seizure pairs. A sidecar entry
in the checksum list establishes that a file is listed. Its event times still
require independent verification.

- The [chb07 summary](https://physionet.org/files/chbmit/1.0.0/chb07/chb07-summary.txt)
  and sidecar list identify recording 19, while the positive list identifies 18.
  Both remain unresolved.
- In the [chb09 summary](https://physionet.org/files/chbmit/1.0.0/chb09/chb09-summary.txt),
  recording 08 has a second start at 9,196 seconds followed by an end at 9,267
  seconds numbered as event 1. Keep the entire file unresolved pending review.
- The [chb24 summary](https://physionet.org/files/chbmit/1.0.0/chb24/chb24-summary.txt)
  lacks entries for 02, 05, 08, 10, 12, 16, 18, 19, 20 and 22.
- Unknowns carry null intervals. An empty interval list requires an explicit
  zero count consistent with the two release lists.

## Local checks and limits

All 20 available EDFs from ten subjects matched the pinned hashes and payload
sizes. They contain 21 declared seizures spanning 1,452 seconds. Summed recording
duration is 69,371 seconds (19.27 h). The ten within-case gaps between available
recordings ranged from 3 to 32,467 seconds. These gaps include unavailable
recordings and cannot count toward monitored time.

The scanner reads payload blocks of at most 4 MiB. It records zero-based indices
for the 18 requested bipolar derivations, checks scaling, microvolt units and
256 Hz sampling and compares duplicate digital samples across the entire file.
Ten files had 23 signals and ten had 28. Every duplicate T8-P8 pair matched.
The scanner exports relative gaps only and omits header identifiers, absolute
timestamps and waveforms.

The window loader now checks selected summary blocks before cache access,
rejects the two conflicting chb07 entries, checks interval bounds on extraction
and groups both cases of the shared patient together. Cache version 2 excludes
old caches with potentially inferred negatives or case-based groups.
An uncached reconstruction exactly matched the historical 4,037 windows,
labels, groups and channel names. The original cache was retained.
The legacy loader still discovers files by directory. Its use alone does
not enforce release hashes or freeze an expanded cohort.

## Controlled background pilot

The ten historical cases had 288 additional declared-zero candidates.
For each case, `chbmit-background-v1` selects the first eligible entry in
release RECORDS order. A candidate needs an explicit zero count, no entry
in the positive list and no listed seizure sidecar. Unresolved annotations
cannot enter the pilot. The order and hashes were fixed before downloading
signals. The local plan SHA-256 was
`cc06a93d25b3292a095dc6a58408f8c9f4f0fca7006164c842c1ff128e5e9182`.
No subject was added. This deterministic convenience sample can favor
earlier recordings and does not establish a natural seizure prevalence.

Run these commands from the repository root with the offline metadata
described above. Choose a new run directory. Only `fetch` accesses PhysioNet.

```bash
python scripts/pilot_chbmit.py plan --metadata outputs/audit/part0_20261218 --run outputs/part2/example
python scripts/pilot_chbmit.py fetch --metadata outputs/audit/part0_20261218 --run outputs/part2/example
python scripts/pilot_chbmit.py extract --metadata outputs/audit/part0_20261218 --run outputs/part2/example
python -m pytest -q -rs tests/test_chbmit.py tests/test_chbmit_pilot.py
```

All three CLI stages check the v1 plan digest above. The two later stages
also compare the selection with the saved plan. Direct Python calls to
`extract_pilot` check the same digest before processing. Preserve the
original field and recording order when loading the JSON. A different
cohort or annotation revision requires a separately versioned protocol.
Downloads are sequential and limited to 64 MiB per file with a 4 GiB
free-space reserve. Repeating `fetch` checks and reuses verified files.
New files are published locally via a hard link on the same filesystem
under ignored `outputs/part2/background-v1/`. The original data tree and
its experiment configurations stay separate. Do not copy pilot EDFs into
that tree, since the historical loader discovers files by directory.

### Results

| Source | Files | Seconds | Full 4 s windows | Ictal | Background | Guarded | Tail seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical seizure-bearing files | 20 | 69,371 | 17,342 | 367 | 16,860 | 115 | 3 |
| Added declared-zero files | 10 | 36,025 | 9,004 | 0 | 9,004 | 0 | 9 |
| Pilot | 30 | 105,396 | 26,346 | 367 | 25,864 | 115 | 12 |

The additional EDFs occupy 439,049,216 bytes. All 30 recordings passed
checksum, duration, event-bound, montage, sampling, duplicate-channel
and chronological overlap checks. Within-case gaps range from 2 to
282,785 seconds. File-time totals exclude gaps. Declared zero means no
seizures were reported in the supplied annotation sources. Sidecar timing and raw
signal checks are documented in the subsequent review.

### Memory and output contract

The pilot maps one EDF read-only and scales one complete channel at a time.
The existing offline filter and downsampling run independently per channel
before the filtered channels are spooled to a temporary file. The extractor
reads 32 windows at a time and writes one feature archive per recording.
Memory remains dependent on single-channel length. The pilot caps duration
at four hours. The general feature transform also limits float64 conversion
to batches of 64. The historical dataset loader still materializes windows
and should not be used to assemble an expanded cohort in RAM.

Each local archive contains 52 features, a label, and the original 256 Hz
start index for each full window. The pair of recording path and start index
identifies each row. Group by the stored subject for future patient splits.
Codes 1 and 0 mean ictal and background. Code -1 marks a guard, excluded
from ordinary binary training and scoring. Ictal overlap of at least two
seconds takes priority over guards. No negative windows were thinned.
Partial tails remain in the summary as excluded time. Require the complete
`features/summary.json` and check its archive digests before subsequent use.

On two one-hour chb01 files (01 and 03), separate single-threaded Windows
processes compared the published 201277e loader and feature code with
negative sampling disabled against the pilot. Peak working sets were
726.2 and 229.5 MiB respectively. Processing took about 4.0 and 5.3 seconds
respectively in a single run. All 1,794 common rows had identical labels
and features. The pilot retained the six guarded rows separately.
The initial 30-file run took 86.94 seconds including verification, peaked
at 240.6 MiB and produced 11,237,974 bytes of feature archives.
A fresh extraction completed in 80.35 seconds with a peak of 240.1 MiB.
All 30 archive hashes and summary fields except elapsed time matched.
Reapplying the original sampling indices reproduced the labels, subjects
and all 52 feature values computed from the 4,037 historical cached windows.
The publication review also applied the EDF reader, full-channel filter
and feature extractor from commit `201277e` to all 30 files. All 52
features matched exactly on all 26,346 windows, including guarded windows.
An independent calculation from the time intervals reproduced every label.
These are local observations, not a hardware-independent performance guarantee.

No model fitting, event scoring, alarm rates or external validation were
part of this pilot. Further expansion needs an explicit storage budget,
signal-quality review and annotation adjudication.
