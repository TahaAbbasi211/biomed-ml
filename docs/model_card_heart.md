# Model card · Cleveland heart disease classification

[Research results](RESULTS.md) · [Archived estimates](nested_bootstrap_summary.json) · [Replay guide](REPRODUCIBILITY.md) · [Source and citation](RESULTS.md#data-and-citation)

**Decision unit** · One tabular row. Use this study to compare preprocessing and hyperparameter selection on a small classification task. It provides no validated screening threshold, future risk horizon or treatment recommendation.

## Population and labels

The included [CSV](https://github.com/TahaAbbasi211/biomed-ml/blob/v0.2.1/data/heart/heart.csv) has 303 rows, 13 predictors and a binary target. The positive class is the supplied value 1 (139 rows), with 164 zeros. The [loader](../src/biomed/datasets/heart.py) reads the supplied labels directly. The original severity-to-binary conversion was not independently reconstructed. No person key is present. Validation assumes one independent observation per row.

| Fields | Fitted inside each training partition |
|---|---|
| age, trestbps, chol, thalach, oldpeak | Median imputation and standardization |
| sex, cp, fbs, restecg, exang, slope, ca, thal | Most frequent value and one-hot encoding, unknown categories ignored |

The [audit](audit/baseline_summary.json) found four missing ca and two missing thal entries. The loader separates the target before [preprocessing](../src/biomed/preprocessing.py). Prediction presumes the clinical measurements are already available. Earlier screening decisions may precede these investigations.

## Models and evaluation

[Logistic regression](../configs/heart_logreg.yaml) scales the encoded vector again and uses balanced class weights with a 1,000-iteration cap. The [default forest](../configs/heart_rf.yaml) uses 300 balanced trees. Five stratified outer folds use seed 42. Nested variants select by ROC-AUC in three inner folds, refit on the outer training rows and evaluate the held-out rows.

<!-- results:heart -->

| Model | Fold F1 | Fold ROC-AUC | Pooled ROC-AUC [95%] |
| --- | ---: | ---: | ---: |
| Logistic | 0.8206 ± 0.0554 | 0.9139 ± 0.0240 | 0.9090 [0.8745, 0.9395] |
| Logistic · nested | 0.8364 ± 0.0509 | 0.9201 ± 0.0250 | 0.9170 [0.8830, 0.9458] |
| Forest | 0.8292 ± 0.0239 | 0.9134 ± 0.0249 | 0.9129 [0.8777, 0.9432] |
| Forest · nested | 0.8090 ± 0.0236 | 0.9071 ± 0.0250 | 0.9033 [0.8669, 0.9352] |

<!-- /results -->

Fold columns show mean ± SD. F1 uses class 1. Pooled intervals use 2,000 fixed-prediction row bootstrap draws at nominal 95% from the [archived study](../scripts/eval_nested_bootstrap.py). The [nested logistic YAML](../configs/heart_logreg_nested.yaml) requests 1,000 draws. Its training grid tests six C values, with 0.05 selected in all five archived outer folds. The nested forest uses 150 trees and searches depth and leaf size, so its contrast also changes the tree count.

## Limits and use

- The [wheel replay](REPRODUCIBILITY.md) reproduced the two logistic fold summaries. Replay verifies software consistency. It cannot resolve source label provenance or subgroup performance.
- The study has no external site or temporal validation. Small sample size, referral patterns, missingness and changes in measurement protocols could affect transport. Performance across age and sex groups is unverified.
- [Permutation scores](explain_summary.json) describe predictive dependence on fields in held-out rows. Clinical relationships and correlated measurements complicate interpretation. Balanced class scores have no demonstrated calibration as individual risk probabilities.
- Use the [checkout example](../README.md#quick-start) to fit fresh folds. This task has no clinical deployment or Streamlit scoring path.
