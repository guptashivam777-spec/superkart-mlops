---
library_name: sklearn
tags: [regression, tabular, sales-forecasting, mlops]
---
# SuperKart Sales Forecast Model

Predicts `Product_Store_Sales_Total` (revenue for one product in one store).
Selected model: **RandomForest** with params `{'max_depth': None, 'min_samples_leaf': 4, 'n_estimators': 200}`.

| Model | CV R2 | Test R2 | Test RMSE | Test MAE | Test MAPE |
|---|---|---|---|---|---|
| RandomForest | 0.9278 | 0.9317 | 279.2 | 105.3 | 3.83% |
| GradientBoosting | 0.9248 | 0.9291 | 284.5 | 122.8 | 4.55% |
| XGBoost | 0.9244 | 0.9270 | 288.7 | 120.3 | 4.40% |

Input: the cleaned SuperKart features (see dataset `TylerShiv77/superkart-sales-dataset`).
The saved object is a full scikit-learn pipeline (scaling + one-hot encoding + model).
