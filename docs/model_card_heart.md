# Model Card: UCI Cleveland Heart Disease (`heart_cleveland`)

Back to [README](../README.md) · [Limitations](LIMITATIONS.md)

## Intended use

Research and educational benchmarking of tabular clinical classification with
fold-safe preprocessing (`heart_tabular`: imputation, scaling, and one-hot
encoding fitted inside each CV fold) inside `biomed-ml`.

## NOT intended use

- **Not clinically validated and not a medical device.**
- Do not use for coronary artery disease screening, risk stratification,
  clinical diagnosis, or patient management.

## Data

- **Source:** UCI Machine Learning Repository — Cleveland Heart Disease dataset
  (`data/heart/heart.csv`).
- **Size & classes:** **303** patient rows, **13** clinical features (`age`,
  `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`,
  `oldpeak`, `slope`, `ca`, `thal`), and binary target (`0`: 164 patients, `1`:
  139 patients). Missing values remain as `NaN` in the raw CSV (`ca`: 4 missing,
  `thal`: 2 missing) and are imputed inside each fold.
- **Citation:** Detrano R, Janosi A, Steinbrunn W, Pfisterer M, Schmid JJ,
  Sandhu S, Guppy KH, Lee S, Froelicher V (1989). International application of
  a new probability algorithm for the diagnosis of coronary artery disease.
  *American Journal of Cardiology* 64(5), 304-310.

## Preprocessing & features

- **Feature extractor:** `RawFeatures` passing the 13 clinical columns through
  (`HeartDiseaseDataset.feature_names`).
- **Fold-safe preprocessor (`heart_tabular` in `src/biomed/preprocessing.py`):**
  - Numeric columns (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): median
    imputation + `StandardScaler`.
  - Categorical columns (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`,
    `thal`): most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
  - Wrapped in `sklearn.pipeline.make_pipeline` so all imputation, scaling, and
    encoding statistics are fitted strictly on training folds.

## Models

- **Logistic Regression (`configs/heart_logreg.yaml`):**
  `heart_tabular` + `StandardScaler` + `LogisticRegression(max_iter=1000, class_weight="balanced")`.
- **Random Forest (`configs/heart_rf.yaml`):**
  `heart_tabular` + `RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)`.

## Evaluation protocol

- **Cross-validation:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
  (`grouped: false`, one row per patient). Values are `mean ± std` over the 5 folds.

## Results

| Model | Config | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic regression | `configs/heart_logreg.yaml` | 0.8415 ± 0.0451 | 0.8498 ± 0.0645 | 0.7979 ± 0.0851 | 0.8206 ± 0.0554 | 0.9139 ± 0.0240 |
| Random forest | `configs/heart_rf.yaml` | 0.8449 ± 0.0246 | 0.8421 ± 0.0529 | 0.8201 ± 0.0438 | 0.8292 ± 0.0239 | 0.9134 ± 0.0249 |

With only 303 samples (~60 patients per validation fold), a single test-split
ROC-AUC has high variance, as shown by the fold-to-fold standard deviations
above.

### Nested CV & 95% bootstrap CIs (`5 × 3` CV, `2,000` replicates, `seed = 42`)

| Model & Evaluation | Config | Accuracy | F1 | ROC-AUC (CV) | ROC-AUC 95% Bootstrap CI | Inner Best -> Outer Gap |
|---|---|---:|---:|---|---|---|
| Logistic regression (default) | `configs/heart_logreg.yaml` | 0.8415 ± 0.0451 | 0.8206 ± 0.0554 | 0.9139 ± 0.0240 | 0.9090 `[0.8745, 0.9395]` | — |
| Logistic regression (nested `C`) | `configs/heart_logreg_nested.yaml` | 0.8547 ± 0.0413 | 0.8364 ± 0.0509 | 0.9201 ± 0.0250 | 0.9170 `[0.8830, 0.9458]` | 0.9126 -> `-0.0075` |
| Random forest (default, 300 trees) | `configs/heart_rf.yaml` | 0.8449 ± 0.0246 | 0.8292 ± 0.0239 | 0.9134 ± 0.0249 | 0.9129 `[0.8777, 0.9432]` | — |
| Random forest (nested, 150 trees) | `configs/heart_rf_nested.yaml` | 0.8252 ± 0.0242 | 0.8090 ± 0.0236 | 0.9071 ± 0.0250 | 0.9033 `[0.8669, 0.9352]` | 0.9126 -> `+0.0055` |

On this small 303-patient cohort, stronger `LogReg` regularization (`C = 0.05`
selected in all 5 outer folds) improves OOF ROC-AUC by `+0.0080` (`95% CI
[+0.0004, +0.0156]`, paired bootstrap `p = 0.0370`), while tuning RF depth over
small inner folds shows mild selection optimism (`+0.0055`) and trails the
default 300-tree forest (`p = 0.0520`; see
[nested_bootstrap_summary.json](nested_bootstrap_summary.json)).

## Explainability

![Heart disease held-out permutation importance](explain_heart_importance.png)

Permutation importance (`scoring="f1"`, `n_repeats=5`, `seed=42`) was computed on
the held-out validation folds of 5-fold `StratifiedKFold(seed=42)` across all
303 patients using `configs/heart_rf.yaml` (permuting the 13 raw clinical
columns prior to `heart_tabular` preprocessing; see
[explain_summary.json](explain_summary.json)). Fluoroscopy vessel count `ca`
(`0.0831 ± 0.0200` F1 drop), chest pain type `cp` (`0.0494 ± 0.0067`), and
thalassemia defect `thal` (`0.0414 ± 0.0328`) rank highest, followed by
ST-depression features `oldpeak` (`0.0317 ± 0.0236`) and `slope`
(`0.0288 ± 0.0166`). Large fold-to-fold error bars across secondary features
(`sex`, `chol`, `thalach`, `exang`) reflect the small 303-patient sample size.
TreeSHAP was skipped gracefully because the evaluated estimator is a
scikit-learn `Pipeline` rather than a bare `RandomForestClassifier`.

## Known limitations

- **Small single-center cohort:** Only 303 patients (~60 per validation fold)
  from a historical single-institution dataset (Cleveland Clinic Foundation, late
  1980s), leading to noticeable fold-to-fold metric and importance variance.
- **Population & practice shift:** Modern diagnostic imaging, clinical
  definitions, patient demographics, and prevalence differ substantially from
  the 1989 Cleveland cohort.
- **Not externally validated:** No external hospital cohort evaluation is
  included; see [LIMITATIONS.md](LIMITATIONS.md) for overall repository caveats.

## Ethical / safety note

Clinical risk scores trained on small historical cohorts can underperform on
underrepresented demographic groups or modern clinical settings. False negatives
risk delaying care for coronary disease; model outputs are uncalibrated and for
educational demonstration only.

## Reproduce

```bash
python -m biomed.pipeline configs/heart_logreg.yaml
python -m biomed.pipeline configs/heart_rf.yaml
python -m biomed.pipeline configs/heart_logreg_nested.yaml
python -m biomed.pipeline configs/heart_rf_nested.yaml
python scripts/eval_nested_bootstrap.py --tasks heart
python scripts/explain_models.py --tasks heart
```
