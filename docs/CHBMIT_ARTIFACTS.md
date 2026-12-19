# CHB-MIT artifact review and Part 2 handoff

The [frozen pilot](CHBMIT_INVENTORY.md) contains 30 recordings, 10 subjects
and 21 annotated seizures. The [quality index](CHBMIT_QUALITY.md) preserves
all 26,346 complete windows. The primary policy is **retain every complete
window**. Keep the 115 guarded windows in chronological order with their
original guard codes. No row, event or channel was removed, clipped,
interpolated or relabeled during this review.

## Why the flags cannot serve as exclusion criteria

We intersected the union of flagged four-second windows with the exact
256 Hz annotation intervals, including partial overlaps and guard rows.
This counts annotated time that a hypothetical exclusion would remove.
It measures data coverage only. No detector was trained or scored.

| Exclusion considered | Windows | Annotated seconds lost | Events affected | Entire events lost |
|---|---:|---:|---:|---:|
| Flat runs | 66 | 36 | 4 | 0 |
| EDF limits | 1,196 | 474 | 12 | 1 |
| Large range | 2,701 | 907 | 15 | 1 |
| Large step | 6,679 | 1,088 | 20 | 3 |
| 60 Hz concentration | 90 | 0 | 0 | 0 |
| Any flag | 7,118 | 1,216 | 20 | 5 |

Rules overlap. Excluding any flagged row would lose **83.75% of 1,452
annotated seconds**, leaving 236 seconds. A separate sample-by-sample mask
reproduced the interval calculation. The percentage of flagged ictal rows
exceeded the percentage of flagged background rows for every pilot subject.
Classified rows use the two-second overlap rule, so multiplying the 306
flagged ictal rows by four would give the wrong duration.

## Raw traces and frequency comparison

We selected four intervals after looking at QC runs. They illustrate
specific flags and cannot estimate prevalence. We used unfiltered, unresampled
signals and all 18 selected derivations. Each reference contains every other
label-0 window in the same recording, including flagged background. References
may differ in state, time, length and signal quality. In particular, the
chb19 target is inside a seizure, so differences cannot isolate artifact effects.

| Recording | Target seconds [start, end) | Target / reference windows | Minimum channels flagged per target window | 40–100 Hz fraction, target / reference |
|---|---:|---:|---|---:|
| chb02_16+ | 0–2,648 | 662 / 212 | 11 step | 73.75% / 1.59% |
| chb08_05 | 3,424–3,600 | 44 / 803 | 10 EDF limit | 64.05% / 3.24% |
| chb03_01 | 804–820 | 4 / 878 | 12 flat | 6.03% / 2.63% |
| chb19_28 | 336–352 | 4 / 878 | 13 flat | 9.61% / 1.84% |

Each four-second trace is independently demeaned and analyzed with a Hann
periodogram, 0.25 Hz spacing and density scaling. Band fractions use the
sum of bins within inclusive endpoints divided by 1–100 Hz power. Report
the median across valid windows for each channel followed by the median
across channels. A zero denominator has no fraction. Spectra do not join
discontinuous windows. The local figure shows the channel with the most
target-rule hits, breaking ties by montage order, and the middle window
of each ordered set. The plotted spectra use the pointwise median over
each full set. Waveform axes are shared within each comparison.

- **chb02_16+** showed rapid fluctuations with multiple narrow peaks.
  The median spectrum peaked at 76 Hz in 11 of 18 derivations. A single
  60 Hz rule captures only part of the observed high-frequency structure.
- **chb08_05** showed repeated large transients and spectral peaks near
  44 and 76 Hz. Median within-window step frequency across channels was
  52.40% of adjacent pairs versus 2.88% in the reference.
- **chb03_01** showed a large transient followed by settling and a plateau
  in the illustrated F7-T7 trace. The median fraction of equal adjacent
  samples was 44.87% versus 3.61%.
- **chb19_28** had a flat segment followed by large fluctuations in the
  illustrated FP1-F7 trace. The corresponding fractions were 38.07% and
  3.40%. The full interval lies inside the supplied event boundaries.

Step and equal-pair fractions here count pairs within windows. The original
QC step flag also checks jumps across a window boundary. The flat flag
requires a run of at least one second. These observations cannot establish
the physical source of interference, tissue origin or clinical significance.

## EDF calibration limits

Across 485,664,768 selected channel samples, including partial tails, 167
values equaled a declared digital endpoint and 113,342 fell strictly outside
the declared range. Excursions occurred in 29 files. All full-window
digital endpoint-or-excursion masks agreed with the original physical-limit
flags. The EDF checksums matched the pinned release. The reader linearly
extrapolates beyond the declared calibration range. Treat the corresponding
microvolt values with caution. This evidence does not establish hardware
saturation or a corrupted download.

## Policy for downstream research

1. Preserve raw files, the frozen cohort, all sample positions and the
   original annotations. Keep quality information as a separate review layer.
   Do not use the labels, event markers or quality flags to gate predictions.
2. Keep the full eligible timeline as the primary denominator. Reset at each
   recording. Keep gaps and incomplete tails outside scored time. Never join
   two recordings across a gap. Never use a guard as an extra target class.
3. Reject an inconsistent identity, checksum, annotation, channel order or
   timeline and investigate the source before analysis. Never turn missing
   evidence into a negative example.
4. Any future artifact correction or exclusion requires a separate protocol,
   training-only parameter estimation and reporting of lost time by subject
   and event. Retain the unmodified analysis as a comparator. These exploratory
   results do not authorize tuning on a future validation set.

## Reproduce locally

Follow [quality preparation](CHBMIT_QUALITY.md) first. Use the independent
digest retained when that run was produced. The audited local quality report
had SHA-256 `130101f6ef1e1e6ce781bf37139bac3d0c259f4ea580c46245698b39071053f2`.
A fresh environment may produce different archive digests. Verify provenance
before using a new one.

```powershell
python scripts/review_chbmit_artifacts.py --metadata outputs/audit/part0_20261218 --quality outputs/part2/quality-example --quality-sha256 $trustedQualityDigest --output outputs/part2/artifact-example
python -m pytest -q -rs tests/test_chbmit_artifacts.py tests/test_chbmit_quality.py tests/test_chbmit.py
```

Set `$trustedQualityDigest` to the retained value. Keep `private_traces.png`
and `review.json` local. The script rechecks source hashes and reads existing
data only. Its local runtime was 29.15 s with a 290.4 MiB peak working set.
All findings describe this selected offline pilot. External clinical
adjudication, broader acquisition and alarm evaluation remain outside Part 2.
