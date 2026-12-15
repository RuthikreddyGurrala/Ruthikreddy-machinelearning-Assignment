# Member 8 diabetes classification

Run the analysis from this directory:

```bash
python3 main.py
```

The script reads `../data/MLNN_assignment_data_2026A.xlsx` from the `Data`
sheet. It recovers string-formatted numeric and target values, logs recovery
and missing-token counts, removes exact duplicate rows before splitting, and
uses stratified 75/25 and 70/30 splits with random state 88.

Preprocessing is fitted inside each model pipeline and CV training fold. The
custom transformer derives the Age replacement median from valid training-fold
ages, masks zero values in Glucose, BloodPressure, and BMI, and appends
`Insulin_zero_flag` and `SkinThickness_zero_flag` while retaining those two
raw clinical zero values. `KNNImputer(n_neighbors=3)` is then fitted only on
the corresponding training partition. The primary tuning metric is F2 score
with five-fold stratified cross-validation and 25 randomized candidates for
each estimator and split.

## Outputs

- `results_summary.json`: source cleaning audit, split shapes and class counts,
  baseline and tuned metrics, winning-candidate CV folds and statistics,
  confusion counts, named feature importances, and masked error profiles.
- `figures/eda_class_balance.png`: class counts and percentages across the
  complete dataset and both train/test split pairs.
- `figures/eda_feature_boxplots.png`: descriptive-copy boxplots by outcome.
- `figures/eda_pearson_heatmap.png`: Pearson correlation heatmap.
- `figures/eda_pedigree_age_scatter.png`: pedigree function versus age by
  outcome.
- `figures/confusion_*.png`: tuned model confusion matrices for each split.
- `figures/convergence_*.png`: training and inner-validation convergence
  curves for both model families and split designs.
- `figures/importance_*.png`: named feature importances for tuned models.

Install dependencies with `python3 -m pip install -r requirements.txt` if
needed.
