# ECG calibration and model selection on MIT-BIH DS1

[ECG overview](ECG.md) · [Strict split](ECG_STRICT.md) · [Aggregate results](ecg_calibration_nested_summary.json)

## Scope and correction

Part 1B studies **internal generalization to held-out DS1 subjects**. The cohort has
22 subjects and 50,969 usable annotated beats (45,824 N, 943 S, 3,788 V and
414 F). The entry point requires exactly DS1 with caching off. Both DS2
populations stay outside this experiment.

**SCI-002.** The archived [Stage B analysis](ecg_stage_b_ds1.json) divided a
global out-of-fold (OOF) matrix a second time. Consider two original folds A
and B. A base fit predicting B trained on A. If A is later held out to test
calibration, the training scores from B already depend on A through that base
fit. Excluding A's own rows from the calibration fit leaves this path open.
The Part 0 audit traced it in all five folds. The problem affects reported
second-stage DS1 performance. It does not by itself establish use of DS2 in
a base fit or quantify the bias. Archived numbers and plots remain as recorded.

## Training and evaluation

```mermaid
flowchart TD
    DS["DS1 with subject, record and beat IDs"] --> O["Five outer subject folds"]
    O --> T["Outer training subjects"]
    O --> V["Reserved outer validation subjects"]
    T --> I["Three inner subject folds"]
    I --> A["Fit transforms and fixed base on inner training rows"]
    I --> B["Inner validation rows"]
    A --> P["Predict and align to N, S, V, F"]
    B --> P
    P --> M["One inner OOF probability vector per outer training beat"]
    M --> C["Fit temperature and sigmoid maps"]
    C --> W["Train decision weights on mapped inner scores"]
    T --> R["Refit one fresh base on all outer training rows"]
    V --> Q["Predict raw outer probabilities"]
    R --> Q
    C --> F["Apply frozen maps"]
    Q --> F
    W --> D["Apply frozen decision rules"]
    F --> D
    Q --> E["Score reserved rows for each rule"]
    F --> E
    D --> E
    E --> G["Summarize folds and pool complete outer predictions"]
```

1. Seed 42 defines shuffled `StratifiedGroupKFold` outer assignments. Each
   inner seed is 42 + 100 + the zero-based outer fold number. All methods
   use the same outer rows. The split design uses labels for stratification.
   Given those assignments, no outer validation outcomes enter training.
2. Subject IDs define validation and model groups. Recording IDs define
   R-R history, template residuals and signal context. Stable beat IDs track
   local predictions. The 90 rich features are deterministic, label-free and
   computed once per whole recording. Each recording belongs to one subject.
   All learned feature and preprocessing states start fresh in each training
   partition. Only the logistic model standardizes these 90 columns.
3. Each training beat receives one aligned prediction from an inner model
   trained without its subject. Calibration sees this matrix and only the
   outer training labels. One new base model then fits the full outer training
   set. Its probabilities are shared across the prespecified rules of that
   fold. A single refit simplifies inference but its larger training population
   can shift score distributions relative to the inner fits. An ensemble
   requires several inference models and has different variance. The historical
   calibrated CNN ensemble is a separate protocol.
4. Temperature scaling minimizes multiclass log loss on log probabilities
   with a scalar temperature bounded from 0.1 to 20. Sigmoid calibration fits
   a one-vs-rest logistic regression on each log probability, followed by
   normalization. Numerical clipping for log inputs uses 1e-7 **after**
   validation. Isotonic calibration is implemented and tested synthetically.
   Sparse patient support, especially for F, limits the evidence for flexible
   calibration curves, so the primary comparison prespecifies only raw,
   temperature and sigmoid probabilities.
5. The calibrated argmax rule uses unit weights. Two additional rules multiply
   **sigmoid** probabilities by decision weights and take the largest score.
   N stays at 1. The S grid is 0.25, 0.4, 0.5, 0.65, 0.8, 1, 1.5, 2, 3, 4,
   6, 8, 12. V uses 0.5, 0.75, 1, 1.5, 2. Each policy maximizes pooled inner
   N/S/V macro-F1, breaking exact ties by S F1 then grid order. The calibrator
   and weights train jointly on the same inner OOF rows. Only the independent
   outer predictions measure performance. Comparing calibrators for selection
   inside that training set would require another cross-fitting layer.
6. **STAT-005.** The primary positive F weight is 1 (configurable). The
   historical zero policy suppresses F decisions. Earlier DS2 observations
   informed that design. The contrary rationale in [the archived grid
   file](ecg_weights_ds1.json) is incorrect. Its DS1 frequency explanation
   was retrospective. Record 208 accounts for 372 of 414 F beats. Neither
   the current DS1-only grid search nor removing record 202 from DS2 erases
   prior exposure. DS2_STRICT remains an internal cohort.

## Implementation safeguards

- **ENG-005.** `evaluation/probabilities.py` checks the class vocabulary,
  shape, row count, finite values, bounds and unit row sums (absolute
  tolerance 1e-6). It places columns by label and pads absent classes with
  zero. Binary models use label 1. Array-only bootstrap callers supply
  label-1 scores or ordered [0, 1] matrices. A weighted classifier exposes
  its full vocabulary and keeps probabilities separate from decision scores.
  A balanced [0, 2] fixture formerly gave [0.5, 0, 0, 0] after OOF assignment.
  The aligned result is [0.5, 0, 0.5, 0]. Old weighted pickle state migrates
  to the original integer vocabulary on load.
- **Review corrections.** For arbitrary class identities, pass the ordered
  vocabulary as `labels` to `expected_calibration_error`. Its `class_index`
  selects a zero-based column. A calibration map keeps unobserved classes at
  zero. When the remaining calibrated scores sum to zero, it normalizes
  the original probabilities over observed classes. With no original support
  there either, it uses uniform mass over those classes. This fallback does
  not repair invalid inputs. A weighted decision with no positive eligible
  score raises an error. The mixed grid records candidate exclusions, and a
  fixed-F grid fails if the entire policy lacks support. No beats are dropped.
- **SCI-011.** The fit adapter follows pipeline final steps via sklearn's
  explicit `step__groups` convention with default metadata routing. Weighted
  wrappers delegate recursively. Opt-in estimators declare `accepts_groups`.
  Unrecognized internal validation routes fail explicitly when marked
  `internal_validation`. The configuration factory puts preprocessing
  inside the calibrator's cloned base. An externally fitted pipeline step
  before internal validation, or unsupported stateful feature combination,
  fails before fitting. Use the framework fit adapter. Arbitrary third-party
  wrappers and preprocessing already fitted outside it cannot be audited.
- **SCI-010.** With groups, the CNN tries a stratified subject split, then
  seeded group holdouts including exhaustive singleton candidates. Every
  training class must survive. Missing validation classes are allowed.
  Infeasible validation warns and disables stopping, or raises with
  `strict_validation=True`. A zero validation fraction explicitly disables
  it. Ungrouped splitting remains available only without groups. Waveform
  fold normalization moves to the CNN clone. Both auxiliary and signal
  statistics use its actual training rows. `validation_info_` records
  strategy, reason, subject counts, overlap, stopping and epoch history.
- **SCI-008.** Historical HistGB configurations retain sklearn automatic
  stopping. The [audit](audit/RESEARCH_AUDIT.md) found 36 iterations and
  5,097 internal validation beats sharing all 22 training subjects.
  This is a within-DS1 limitation. The research paths disable automatic
  stopping. The calibration comparison fixes 25 iterations in advance,
  independently of the separate selection study. Grouped CV evaluates
  several patient partitions instead of reserving a single validation group.
  The generic nested YAML selects only inside each outer training pool.
  A separate development command scores prefixes of a 150-iteration fit
  at 25, 50, 75, 100 and 150 per grouped fold, breaks ties toward fewer
  iterations and refits the chosen count on all DS1. It checks the realized
  iteration count and stopping flag. No model bundle is exported.

## Reading the metrics

Each row in the comparison below pools the outer predictions over beats.
The JSON also gives equal-weight means of fold metrics, individual confusion
matrices (true rows, predicted columns in N/S/V/F order), precision, recall,
F1 and fitted weights. The two averages answer different questions. Neither
is an equal-patient average. Macro-F1 uses the three or four indicated fixed
labels with zero for undefined class F1. Balanced accuracy averages recall
over classes present in the evaluation labels.

Log loss uses natural logs. Multiclass Brier is the mean over beats of the
**sum** of squared differences from the one-hot outcome, without division by
four. Expected calibration error (ECE) sums absolute confidence-frequency
gaps weighted by bin frequency. Ten equal-width bins on [0, 1] include their
left edge and exclude their right edge except for the last bin, which includes
1. Empty bins contribute zero. Top-label ECE compares maximum probability
with correctness of the probability argmax. S ECE compares P(S) with S
frequency. S average precision (AP) uses the stepwise precision-recall curve
and is undefined without positives. Probability metrics always use the
underlying distribution, including for weighted rules.

## Measured DS1 results

All three fixed, class-balanced models used the same five outer folds and
90 features. The two five-subject folds held out 12,323 and 10,845 beats.
The three four-subject folds held out 8,989, 9,159 and 9,653 beats.
The forest used 50 trees with a minimum leaf size of five. Logistic
regression used standardization and a 1,000-iteration cap. Each HistGB fit
used 25 iterations. No stopping rule viewed validation beats.

| Base | Rule | Accuracy | Balanced accuracy | F1 NSV | F1 NSVF | S precision | S recall | S F1 | F F1 | Mean fold F1 NSV |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HistGB | Raw | 0.9430 | 0.6425 | 0.7443 | 0.5938 | 0.2889 | 0.5652 | 0.3824 | 0.1421 | 0.7535 |
| HistGB | Temperature | 0.9430 | 0.6425 | 0.7443 | 0.5938 | 0.2889 | 0.5652 | 0.3824 | 0.1421 | 0.7535 |
| HistGB | Sigmoid | 0.9472 | 0.4853 | 0.6600 | 0.4950 | 0.1721 | 0.1230 | 0.1435 | 0.0000 | 0.6575 |
| HistGB | Sigmoid + tuned, F = 1 | 0.9380 | 0.5769 | 0.7179 | 0.5384 | 0.2386 | 0.5037 | 0.3238 | 0.0000 | 0.7229 |
| HistGB | Sigmoid + tuned, F = 0 | 0.9381 | 0.5770 | 0.7179 | 0.5384 | 0.2382 | 0.5037 | 0.3235 | 0.0000 | 0.7230 |
| Logistic | Raw | 0.8552 | 0.6017 | 0.5820 | 0.4801 | 0.0769 | 0.3425 | 0.1256 | 0.1747 | 0.6322 |
| Logistic | Temperature | 0.8552 | 0.6017 | 0.5820 | 0.4801 | 0.0769 | 0.3425 | 0.1256 | 0.1747 | 0.6322 |
| Logistic | Sigmoid | 0.9408 | 0.4142 | 0.5695 | 0.4271 | 0.5000 | 0.0021 | 0.0042 | 0.0000 | 0.5582 |
| Logistic | Sigmoid + tuned, F = 1 | 0.8913 | 0.4410 | 0.5840 | 0.4380 | 0.0298 | 0.0954 | 0.0454 | 0.0000 | 0.5984 |
| Logistic | Sigmoid + tuned, F = 0 | 0.8914 | 0.4411 | 0.5840 | 0.4380 | 0.0298 | 0.0954 | 0.0454 | 0.0000 | 0.5984 |
| Forest | Raw | 0.9367 | 0.6065 | 0.7253 | 0.5649 | 0.3206 | 0.4433 | 0.3721 | 0.0838 | 0.7335 |
| Forest | Temperature | 0.9367 | 0.6065 | 0.7253 | 0.5649 | 0.3206 | 0.4433 | 0.3721 | 0.0838 | 0.7335 |
| Forest | Sigmoid | 0.9591 | 0.4848 | 0.6589 | 0.4942 | 0.2983 | 0.0573 | 0.0961 | 0.0000 | 0.6561 |
| Forest | Sigmoid + tuned, F = 1 | 0.9515 | 0.5889 | 0.7477 | 0.5607 | 0.2942 | 0.4517 | 0.3563 | 0.0000 | 0.7575 |
| Forest | Sigmoid + tuned, F = 0 | 0.9515 | 0.5889 | 0.7477 | 0.5607 | 0.2942 | 0.4517 | 0.3563 | 0.0000 | 0.7575 |

The two tuned rules share the sigmoid distribution in each fold. Probability metrics therefore appear once.

| Base | Probability | Log loss | Brier | ECE | S ECE | S AP | Mean fold ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| HistGB | Raw | 0.1970 | 0.0908 | 0.0091 | 0.0240 | 0.2760 | 0.0237 |
| HistGB | Temperature | 0.2009 | 0.0912 | 0.0083 | 0.0282 | 0.2431 | 0.0317 |
| HistGB | Sigmoid | 0.1831 | 0.0808 | 0.0098 | 0.0129 | 0.1865 | 0.0167 |
| Logistic | Raw | 0.7927 | 0.2452 | 0.0926 | 0.0838 | 0.0678 | 0.0954 |
| Logistic | Temperature | 0.4491 | 0.2325 | 0.0497 | 0.1040 | 0.0712 | 0.0786 |
| Logistic | Sigmoid | 0.2226 | 0.0963 | 0.0123 | 0.0059 | 0.0466 | 0.0354 |
| Forest | Raw | 0.2338 | 0.0946 | 0.0649 | 0.0468 | 0.4368 | 0.0638 |
| Forest | Temperature | 0.1934 | 0.0858 | 0.0261 | 0.0268 | 0.4098 | 0.0338 |
| Forest | Sigmoid | 0.1652 | 0.0714 | 0.0125 | 0.0100 | 0.2276 | 0.0237 |

### What changed

- HistGB sigmoid reduced Brier from 0.0908 to 0.0808. It also reduced S
  recall from 0.5652 to 0.1230. Tuning with F = 1 recovered recall to 0.5037,
  with lower precision than raw argmax. Pooled top-label ECE and mean fold
  ECE moved in opposite directions. Pooling can cancel errors across folds.
- Logistic sigmoid reached S ECE 0.0059 while correctly predicting only two
  of 943 S beats. ECE gives heavy weight to the large low-probability bin.
  Average precision adds information about ranking.
- Forest sigmoid with tuned positive-F weights increased N/S/V macro-F1
  from 0.7253 to 0.7477 relative to raw argmax. Four-class macro-F1 fell
  from 0.5649 to 0.5607. S AP fell from 0.4368 to 0.2276. Scalar temperature
  preserved these models' argmax labels, but multiclass normalization and
  different temperatures across folds can change the pooled S ranking.
- Allowing F decisions does not ensure useful detection. The positive-F
  tuned rules predicted F on 11 HistGB, 2 logistic and 0 forest beats,
  with zero true F predictions across all three. The historical zero policy
  suppressed every F decision. The selection objective ignores F F1 and
  the folds have limited F support. These observations cannot identify
  a single cause or justify selecting a final policy.

![Pooled top-label and S calibration](ecg_nested_reliability.png)

![Pooled S precision and recall](ecg_nested_class_s_pr.png)

![Paired fold variability and pooled calibration errors](ecg_nested_calibration_comparison.png)

### Audit and timing

All 45 inner fits and 15 outer refits excluded their corresponding outer
validation subjects. The historical global OOF dependency replay failed
independence in all five folds. A separate local check reconstructed the
temperature and sigmoid transformations from stored coefficients and raw
probabilities. The grid winners, confusion matrices, F1 scores, balanced
accuracy, Brier and both ECE calculations matched direct array calculations.
The exporter rechecked each fold and all pooled metrics. The aggregate
file stores pooled reliability bins per probability source. Full fold bins
remain local.

The synthetic repeat check took 4.80 s. The full sequential CPU comparison
took 863.94 s including feature preparation and local output. HistGB took
601.40 s, logistic regression 85.50 s and forest 166.74 s, each including
scoring. The recorded peak process working set was 479.4 MiB. Methods reuse base
fits, so separate method-level training times would double-count work.

### Separate HistGB iteration study

The three selection folds contained 15/7, 14/8 and 15/7 training/validation
subjects with zero overlap in every pair. The table shows the selection
objective, averaged equally over those three validation folds.

| Boosting iterations | Mean N/S/V macro-F1 |
|---:|---:|
| 25 | 0.744224 |
| 50 | 0.781899 |
| 75 | 0.783252 |
| 100 | 0.782399 |
| 150 | 0.780275 |

The largest mean selected 75 iterations. The final model completed exactly
75 on all 50,969 beats from 22 DS1 subjects with automatic stopping disabled.
The gap to 100 iterations was under 0.001. The data used to choose this count
cannot establish its independent performance. The run took 173.36 s with
a peak process working set of 460.7 MiB. The calibration results above
remain tied to the predefined 25-iteration model.

## Reproduction

Use an editable installation of the repository, the existing requirements,
and the local MIT-BIH WFDB files. Run from the repository root. The smoke
mode uses 192 synthetic rows in 12 groups with 3 × 2 folds, smaller estimators
and an exact repeated execution check. It produces no biomedical scores.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:LOKY_MAX_CPU_COUNT = "1"
python -m pytest -q -rs tests/
python scripts/eval_ecg_calibration_nested.py --smoke --models hist_gb logreg rf --seed 42
python scripts/eval_ecg_calibration_nested.py --models hist_gb logreg rf --seed 42
python scripts/eval_ecg_iterations.py --seed 42
```

Each experiment writes to a new directory under `outputs/part1b` and prints
the directory name. For a single fixed-model comparison pass `--models hist_gb`.
The second study keeps its fitted model in memory only. Substitute the two
real run directory names below. Use an unused output path.

```powershell
python scripts/plot_ecg_calibration_nested.py --run outputs/part1b/20261218T191415114982Z --iterations outputs/part1b/iterations_20261218T192850220190Z --out outputs/part1b/verified
```

The exporter recomputes metrics and weighted decisions from local NPZ files
and verifies paired beat order, coverage and split membership before plotting.
The public JSON omits sample and subject identifiers. Full local fold evidence
includes `inner_rows_i` (indices into the common sample table), `inner_fold_i`
and `inner_proba_i` in that row order. Keep these files local. The report
identifies the checkout SHA and dirty state at execution. The SHA alone
predates the working-tree changes.

For future use, `configs/research_ecg_hist_gb_ds1_cv.yaml` describes the
fixed model. `configs/research_ecg_hist_gb_nested.yaml` describes a separate
5 × 3 evaluation of the iteration-selection rule using the generic pipeline.
That full grid experiment is **unexecuted** here. The reported selection
study uses three grouped folds and a final DS1 refit. The synthetic tests
exercise both paths. The old Stage B CLI retains its entry point, but rejects
attempts to score calibration by re-splitting supplied global OOF scores.
Its optional global development weights are trained after outer prediction
and never used in reported outer scores.

## Limits

### Logistic regression reproducibility

Pooled raw N/S/V macro-F1 was 0.581971 in the archived Windows run and
0.584009 in the independent Linux review. A fixed seed controls randomness,
but floating-point reductions, solver stopping tolerance and numerical
libraries can still change decisions. Record the solver, tolerance, training
order, thread count and NumPy, SciPy, scikit-learn and BLAS versions.

On DS1 outer fold 2 (seed 42, 40,124 training and 10,845 validation beats),
we reversed only the training rows, refitting the scaler and balanced
L-BFGS classifier each time. The Windows diagnostic used one thread and a
5,000-iteration cap. All four fits finished without convergence warnings.

| Tolerance | Windows iterations, original / reversed | Changed labels, Windows | Changed labels, external Linux review |
|---|---:|---:|---:|
| 1e-4 | 202 / 233 | 82 | 28 |
| 1e-7 | 790 / 817 | 0 | 0 |

At 1e-4 the original order matched the archived fold. Both tighter fits
differed from that reference on 99 beats. This one-fold diagnostic shows
sensitivity without identifying the cause of the platform difference.
The benchmark retains its original tolerance, iteration cap and scores.

### Generalization

This is one internal split design with correlated beats and few independent
subjects. The study has no external cohort, clinical outcomes or uncertainty
estimates for retraining. Expert R peaks, future intervals, zero-phase
filtering and full recording templates limit interpretation to offline
classification. A reduction in calibration error can coincide with weaker
minority-class decisions. Fold differences are descriptive. No DS2 score,
full CNN refit, significance claim or deployment recommendation follows
from this study.
