# Notebook execution order

Run from the project root with the project kernel selected in VS Code.

1. `00_extract_scope_split.ipynb`
2. `01_data_cleaning.ipynb`
3. `02_detailed_eda.ipynb`
4. `03_feature_engineering_encoding.ipynb`
5. `04_business_baselines.ipynb`
6. `05_linear_regression_regularization.ipynb`
7. `06_tree_based_regression.ipynb`
8. `06_1_advanced_tree_model_comparison.ipynb`
9. `07_hyperparameter_tuning.ipynb`
10. `08_explainability_error_analysis.ipynb`
11. `09_final_holdout.ipynb`

Notebook 00 writes the chronological holdout but does not inspect holdout demand distributions.
Notebook 02 uses only the training split for exploratory analysis.
Notebook 06 selects a development model using validation only; holdout remains untouched.
Notebook 09 is the first notebook that reads `holdout_untouched.csv`.

## Notebook commenting rule

Every code cell should include enough comments for a reviewer to understand:

- what business or modeling step the cell performs
- why the step is needed for workforce demand forecasting
- which files are read or written
- how the step protects chronological validation or avoids leakage

Use comments as teaching notes, not just code labels. Future notebooks should follow the same style.
