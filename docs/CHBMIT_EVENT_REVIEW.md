# CHB-MIT event errors and timing sensitivity

[Primary protocol](CHBMIT_EVENTS.md) · [Review counts](chbmit_event_review.json) · [Signal quality rules](CHBMIT_QUALITY.md)

## Scope and checks

This post-hoc review covers the same ten patients and 21 annotated seizures.
The model, patient folds, thresholds and two-window primary rule remain fixed.
All nine inner validation patients per fold came from the corresponding outer
training set. The test patient's records never entered that selection. The
quality flags are descriptive and have no influence on scoring or eligibility.

A fresh evaluation reproduced the complete decision audit and all 30 held-out
score archives byte for byte. Only elapsed time changed in the aggregate report.
An independent sequential implementation reconstructed every primary warning
onset, end, event assignment, duplicate and first detection. A separate direct
check of sliding score sequences reproduced the six detection and false-alarm
counts below. Synthetic tests also compare all 1,022 binary score sequences of
length one through nine and reject shifted, incomplete or misidentified input.

## False notifications

For each decision timestamp outside a seizure with two complete preceding windows,
inspect the eight seconds ending there. A pair is flagged if any channel in
either window carries any Part 2 flag. Include low scores and ongoing warnings.
Exclude the file cutoff and reset at every recording. A nonictal decision time
may have ictal samples in its history. Each policy has 25,922 comparison
timestamps. Overlapping pairs are correlated. These descriptive denominators
do not replace the primary 29.27-hour exposure.

| Measure | Fixed 0.50 | Nested 0.99 |
|---|---:|---:|
| False onsets after flagged pairs / 8,867 | 297 | 46 |
| False onsets after unflagged pairs / 17,055 | 266 | 22 |
| False per 1,000 flagged timestamps | 33.49 | 5.19 |
| False per 1,000 unflagged timestamps | 15.60 | 1.29 |
| Patients with higher / equal / lower flagged rate | 8 / 1 / 1 | 3 / 6 / 1 |
| Equal-patient mean excess per 1,000 | 14.62 | 3.33 |
| False onsets within 60 s of a seizure boundary | 15 | 2 |

The proximity screen uses the minute preceding onset and the minute beginning
at offset within the same recording. It gives no extra detection credit.
In the nested policy, 46 false onsets followed a large adjacent-sample step,
30 a large range and 23 a rail flag. These counts overlap. A single patient
contributed 41 false notifications, including 29 after flagged pairs and 12
after unflagged pairs. All 17 false alarms on declared-zero recordings came
from that patient's background file. The pooled association is heterogeneous.
Neither source annotations nor these flags establish the physical cause of an
alarm. Removing flagged windows would also remove substantial ictal exposure
as shown in the [Part 2 review](CHBMIT_ARTIFACTS.md).

## Missed events

Apply these mutually exclusive descriptions in order. Examine the score at each
eligible window end inside the event, including any end exactly at onset.

| Observed condition | Fixed | Nested |
|---|---:|---:|
| Earlier warning still active at onset | 2 | 1 |
| No eligible decision timestamp | 0 | 0 |
| Every eligible score below threshold | 1 | 7 |
| High score without a new qualifying trigger | 3 | 3 |
| Total misses | 6 | 11 |

An earlier warning can count as a false notification and leave a seizure
undetected under onset-only scoring. In one nested miss, the warning began
one second before seizure onset and remained active until twelve seconds
before offset. A different patient missed by both policies had one event
with a single eligible score above 0.50 (peak 0.620) and another with a peak
of only 0.018. Nine of thirteen overlapping rows in the first event carried a
quality flag and zero of eight in the second did. These are score patterns,
without evidence for a specific physiological or acquisition mechanism.

## Sensitivity to the persistence rule

The review specified one, two and three consecutive high windows before
computing these variants. Reuse the primary threshold per fold. Changing
persistence also changes the timestamp of the notification. Every other
matching and clearing rule stays fixed.

| Policy | High windows | Detected / 21 | False | False/h | Median delay (s) |
|---|---:|---:|---:|---:|---:|
| Fixed | 1 | 16 | 1,495 | 51.07 | 7 |
| Fixed (primary) | 2 | 15 | 563 | 19.23 | 10 |
| Fixed | 3 | 16 | 312 | 10.66 | 14 |
| Nested | 1 | 13 | 204 | 6.97 | 17 |
| Nested (primary) | 2 | 10 | 68 | 2.32 | 23.5 |
| Nested | 3 | 8 | 41 | 1.40 | 38.5 |

The fixed three-window rule gains a detection when a previously early warning
moves inside an annotated interval. The same effect occurs for one nested
miss while other detections disappear. Sensitivity need not decrease
monotonically as persistence increases. Delays condition on the events
actually detected. None of the observed pooled rates reached one false
notification per hour. This exploratory comparison does not select a new
operating point. Any new alarm rule needs validation on independent data.

## Reproduce

Run the [primary experiment](CHBMIT_EVENTS.md#reproduce-locally) first. Use the
archive hash printed at generation and kept independently. It covers the raw
bytes of the fold audit and ordered score archives. Serialization or numerical
differences can change the hash. For the reviewed run the digest is also in
the aggregate review. The separate QC hash binds the original timing index.

```powershell
$archive = 'a651e40eb200149f93f5046714bf7bed0e23df9d7eb8c3e90faa9c3776779691'
python scripts/review_chbmit_events.py --run $out --quality $qc --plan "$pilot/plan.json" --quality-sha256 $digest --archive-sha256 $archive --output outputs/part3/review-01
python -m pytest -q -rs tests/test_chbmit_event_review.py tests/test_chbmit_events.py tests/test_seizure_events.py
```

Use a new output directory. Keep `patients.json` and all individual event
details local. The aggregate `review.json` contains counts and summary
statistics without patient identifiers, waveforms or score arrays.
