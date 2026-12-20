# Part 6 statistical and engineering review

[Study](PATIENT_STATISTICS.md) · [Original protocol](STATISTICAL_PROTOCOL.md) · [Review amendment](STATISTICAL_REVIEW_PROTOCOL.md) · [Aggregate measurements](patient_statistics_summary.json)

**Decision.** Keep the four comparisons exploratory. The strongest nominal
signal among the seven tested endpoints was fewer EEG false alarms with
the adaptive tree versus adaptive logistic regression. Its adjusted
p-value was .09375. The study does not justify switching the default model.
No new threshold, model selection or held-out ECG evaluation entered the review.

## Correction to the family

The initial analysis counted a sign-flip test for ventricular recall when only
the V decision weight increased. Holding every score, beat and candidate
fixed makes a loss of V recall impossible. A sign reversal would assign
probability to an impossible effect. Even calling the test descriptive
allowed its small numerical value to advance Holm's step-down procedure.

The [amendment](STATISTICAL_REVIEW_PROTOCOL.md) followed inspection of the
initial results. The revised analysis reports null JSON values for this
test and uses one internally for its reserved slot. The two adjusted EEG
alarm comparisons changed from .65625 to .765625 against the fixed tree
and from .08203125 to .09375 against adaptive logistic regression.
No other tested value, point estimate, bootstrap interval, prediction or
model changed. The nominal Bonferroni intervals still allocate .05/8 per
contrast. Their actual simultaneous coverage is unknown.

## Influence of individual patients

Delete one person at a time from the fixed predictions. The table shows
how many people changed, how far the signed patient mean could move in
either direction and the number of deletions that reversed its sign.
A change to exactly zero does not count as a reversal.

| Comparison | Endpoint | Changed / eligible | Largest absolute shift | Reversals |
|---|---|---:|---:|---:|
| Adaptive vs fixed tree | Sensitivity | 1/10 | 10.00 pp | 0 |
| Adaptive vs fixed tree | False alerts/h | 7/10 | 3.756 | 0 |
| Adaptive tree vs adaptive logistic | Sensitivity | 3/10 | 5.56 pp | 0 |
| Adaptive tree vs adaptive logistic | False alerts/h | 9/10 | .686 | 0 |
| Lower vs original gate | Macro-F1 | 22/22 | .0103 | 0 |
| Lower vs original gate | V recall | 13/17 | 3.34 pp | 0 |
| V weighting vs lower gate | Macro-F1 | 17/22 | .0078 | 1 |
| V weighting vs lower gate | V recall | 11/17 | 1.16 pp | 0 |

The fixed-tree sensitivity gain disappeared with one deletion. The mean
false-alert difference ranged from −5.043 to −.750/h after deletions.
The four-class macro-F1 effect of V weighting ranged from −.00749 to
+.00377. All people remain in the primary estimates. Undefined V recall
is excluded from its own patient mean only.

## Sensitivity to training composition

The review reconstructed all 15 EEG and 33 ECG training lists, excluded
pairs and round assignments, matched their participants and outcome
support to the primary study and rebuilt their summaries. Within each
modality, apply the same 20,000 patient multiplicity vectors across the
three rounds and both policies. Use PCG64 seeded with [6042, cohort size].
Each draw had support for each reported endpoint. Mix the three round
distributions with equal weight. The central 95% range describes these
scenarios only. It carries no general retraining coverage guarantee.

| Paired effect | Round 1 | Round 2 | Round 3 | Central range | Between-round variance share |
|---|---:|---:|---:|---:|---:|
| EEG adaptive minus fixed sensitivity, pp | +5 | 0 | +10 | −10 to +20 | 23.3% |
| EEG false alerts/h | −4.649 | −6.083 | −5.874 | −14.044 to −.100 | 2.6% |
| EEG time in warning, pp | −5.47 | −5.59 | −3.00 | −11.30 to −.45 | 16.2% |
| ECG weighted minus lower macro-F1 | +.00157 | −.00073 | +.00333 | −.00604 to +.01035 | 16.4% |
| ECG V recall, pp | +4.15 | +3.44 | +4.52 | +1.87 to +6.91 | 12.0% |

Use population variances of the simulated distribution. Total variance
equals the average within-round variance plus the variance of the three
bootstrap means. The last column divides the second component by the
total. The JSON uses fractions for sensitivity, warning and recall.
Overlapping fits and the smaller training cohorts of eight and twenty
limit extrapolation. These proportions depend on the three specific
pairings. A full retraining study remains open.

## Small-cohort calibration checks

Each cell gives the percentage of 2,000 simulated cohorts rejecting at
.05, followed by coverage of zero with nominal 95% and 99.375% percentile
intervals. Each cohort used 1,999 fresh draws. See the amendment for
distributions and the JSON for counts and Monte Carlo standard errors.
The largest possible binomial Monte Carlo standard error here is 1.12 pp.

| Zero-mean effects | 10 people | 17 people | 22 people |
|---|---:|---:|---:|
| Independent normal | 5.70 / 89.60 / 96.30 | 5.05 / 91.75 / 98.15 | 4.90 / 93.45 / 98.55 |
| Independent symmetric, 80% ties | .05 / 97.65 / 99.65 | .40 / 96.75 / 98.95 | .60 / 95.40 / 98.80 |
| Centered Bernoulli | 35.55 / 64.30 / 64.45 | 15.60 / 82.90 / 84.65 | 9.40 / 90.60 / 90.90 |
| Normal, correlation .20 between people | 24.40 / 65.90 / 79.20 | 37.75 / 57.60 / 71.75 | 44.20 / 51.60 / 67.30 |

Only the first two scenarios satisfy independent sign exchangeability.
The others test sensitivity to asymmetry and dependence even when the
mean is zero. They cannot estimate the study's actual false-positive
rate. The sparse ten-person simulation produced all ties in 11.15% of
cohorts. High coverage can coincide with little ability to detect changes.

In 2,000 additional ten-person null families, seven Gaussian endpoints
had within-person correlation .50 and the eighth slot was reserved.
At least one rejection occurred in 444 families without correction
(22.2%, MC SE .93 pp) and 64 after Holm (3.2%, MC SE .39 pp).
Multiplicity adjustment still requires valid individual tests.

## Engineering checks

The [reproduction commands](PATIENT_STATISTICS.md#reproduction) keep raw
histories local. The report checks both normalized protocol hashes,
the frozen EEG snapshot, reference support, membership and simulated
rates. The primary analysis rejects inconsistent event identities, hits,
exposure, malformed delays and changes incompatible with pure V weighting.
An independent calculation expanded repeated patient IDs, recomputed
all 16 primary 95% change intervals and enumerated the seven eligible
sign distributions. Tests include negative controls for invalid inputs,
incorrect exclusions, a spuriously advancing Holm step and an explicit
patient-by-round variance calculation.
