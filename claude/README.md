# Diabetes screening with F2 and PR-AUC: Random Forest vs XGBoost

Random Forest and XGBoost on the assignment spreadsheet, tuned for the
**F2-score**, which weights recall twice as heavily as precision. The
other lead metric is **PR-AUC**. ROC-AUC, recall, precision, F1,
balanced accuracy, MCC, accuracy and TN/FP/FN/TP counts are also
reported.

## Run

```bash
pip install -r requirements.txt
python3 main.py
```

The data is read from `../data/MLNN_assignment_data_2026A.xlsx`. A run
takes about 80 seconds on a laptop CPU and writes `results_summary.json`
plus 8 PNG figures (300 DPI, `rocket`) to `figures/`. Two consecutive
runs gave byte-identical files and printed no warnings.

## Steps

1. **Recovery.** The blank first row is skipped and headers are
   stripped. 722 text cells are converted: 396 feature cells (quotes,
   units, comma decimals, "zero") and 326 outcome cells in 10 spellings,
   mapped to 0/1. 157 missing markers become NaN. Unknown text stops the
   run.
2. **Deduplication.** 8 exact duplicates are dropped (776 to 768, 500
   negative and 268 positive) before splitting, and the script asserts
   none remain.
3. **EDA.** The charts come from a descriptive copy in which all five
   biological zeros and the impossible ages (-25, 500) are hidden. That
   copy never reaches a model.
4. **Splits.** Stratified 75/25 (576/192) and 70/30 (537/231),
   `random_state=88`. No test row is identical to a training row.
5. **Pipeline.** Each step is fitted on training rows or CV training
   folds only:
   - `ZeroFlagAgeFixer`, a custom `BaseEstimator, TransformerMixin`:
     - `fit` stores `train_age_median_`, the median of training ages
       between 18 and 100 (29 in every fitted model here);
     - `transform` adds `Insulin_zero_flag` and
       `SkinThickness_zero_flag` and keeps the raw zeros in those two
       columns;
     - it sets Glucose, BloodPressure and BMI zeros to NaN;
     - it replaces ages outside 18 to 100 with `train_age_median_`.
   - `KNNImputer(n_neighbors=3)`.
   - `RandomForestClassifier` or `XGBClassifier`.

   The 10 named columns (8 clinical features and the two flags) are
   kept through the pipeline.
6. **Tuning.** `RandomizedSearchCV(n_iter=25,
   scoring=make_scorer(fbeta_score, beta=2), n_jobs=1,
   random_state=88)` over `StratifiedKFold(n_splits=5, shuffle=True,
   random_state=88)`. PR-AUC, ROC-AUC, recall and F1 are also scored in
   CV. The JSON records:
   - the winning candidate's `best_index_`;
   - its 5-fold means, standard deviations and per-fold F2 and PR-AUC;
   - refit training scores and CV-minus-test gaps.
7. **Diagnostics.**
   - Paired confusion matrices.
   - Train and inner-validation curves on a stratified hold-out from
     the training rows: XGBoost log-loss by round, and Random Forest
     train and validation F2, validation PR-AUC and out-of-bag PR-AUC
     by tree count.
   - Built-in importance over the 10 pipeline columns and test
     permutation importance over the 8 input features (PR-AUC drop).
   - TN/FP/FN/TP means of observed test values, each with its non-NaN
     denominator. Every biological zero and impossible age counts as
     unobserved there, and the Insulin and SkinThickness zero shares
     are listed separately.

## Search distributions

| Model | Distributions |
|---|---|
| Random Forest | `n_estimators` randint(200, 601), `max_depth` {3, 5, 7, 9, None}, `min_samples_split` randint(2, 13), `min_samples_leaf` randint(1, 9), `max_features` {sqrt, log2, 0.6}, `class_weight` {None, balanced, balanced_subsample} |
| XGBoost | `n_estimators` randint(150, 501), `max_depth` randint(2, 7), `learning_rate` loguniform(0.01, 0.3), `subsample` and `colsample_bytree` uniform(0.6, 1.0), `min_child_weight` randint(1, 8), `reg_lambda` loguniform(0.5, 10), `scale_pos_weight` uniform(1, 3) |

## Figures

| File | Content |
|---|---|
| `eda_1_class_count_percentage.png` | Class counts and shares for the 768 rows and each train/test partition |
| `eda_2_boxplot_grid.png` | Boxplots of all 8 features by outcome |
| `eda_3_pearson_heatmap.png` | Pearson correlation |
| `eda_4_pedigree_vs_age.png` | Diabetes Pedigree Function vs Age (valid ages only) by outcome |
| `confusion_tuned_paired.png` | Tuned RF and XGBoost, both splits |
| `convergence_train_validation.png` | XGBoost log-loss and RF score curves |
| `feature_importance_75_25.png`, `feature_importance_70_30.png` | Built-in and permutation importance |

## Notes on imputation

- **Missing Insulin values.** Insulin had 47 missing markers in the
  sheet. KNN fills those NaNs from neighbouring patients, while recorded
  Insulin and SkinThickness zeros stay as zeros and are marked by the
  flags.
- **No scaling.** Features are not scaled before KNN, as this design
  specifies, so wide-range columns such as Insulin dominate the
  neighbour distance.
- **BLAS warnings.** On macOS Accelerate BLAS, the matrix maths behind
  KNN's distances can raise spurious divide, overflow or invalid
  `RuntimeWarning`s. Before muting them, the script compares sklearn's
  distances with a brute-force loop over the first training set.
  - That check saw 3 such warnings.
  - The largest difference was 1.9e-12, and every finite distance
    matched.

  Only then does the script mute that one message, and only from
  `sklearn.utils.extmath`. The check result is stored under
  `settings.knn_distance_check`.
