"""
Step 3 - Model training and registration
Loads train/test from the HF dataset repo, tunes three tree ensembles
(Random Forest, Gradient Boosting, XGBoost), picks the best by cross-validated
score, evaluates it on the held-out test set and registers it on the HF
model hub with a short model card.
"""
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from huggingface_hub import HfApi, hf_hub_download
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "model_building"

HF_USER = os.getenv("HF_USER", "your-hf-username")
HF_TOKEN = os.getenv("HF_TOKEN")
DATASET_REPO = f"{HF_USER}/superkart-sales-dataset"
MODEL_REPO = f"{HF_USER}/superkart-sales-model"
MODEL_FILE = "best_superkart_model.joblib"

TARGET = "Product_Store_Sales_Total"
NUM_COLS = ["Product_Weight", "Product_Allocated_Area", "Product_MRP", "Store_Age"]
CAT_COLS = ["Product_Sugar_Content", "Product_Type", "Store_Size",
            "Store_Location_City_Type", "Store_Type"]

# ---------------------------------------------------------------- 1. Load
def load(name):
    path = hf_hub_download(repo_id=DATASET_REPO, filename=name,
                           repo_type="dataset", token=HF_TOKEN)
    return pd.read_csv(path)

train_df, test_df = load("train.csv"), load("test.csv")
X_train, y_train = train_df.drop(columns=TARGET), train_df[TARGET]
X_test, y_test = test_df.drop(columns=TARGET), test_df[TARGET]
print(f"Train {X_train.shape} | Test {X_test.shape}")

# ---------------------------------------------------------------- 2. Models + grids
preprocessor = make_column_transformer(
    (StandardScaler(), NUM_COLS),
    (OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
)

candidates = {
    "RandomForest": (
        RandomForestRegressor(random_state=42, n_jobs=-1),
        {"randomforestregressor__n_estimators": [100, 200],
         "randomforestregressor__max_depth": [None, 10],
         "randomforestregressor__min_samples_leaf": [2, 4]},
    ),
    "GradientBoosting": (
        GradientBoostingRegressor(random_state=42),
        {"gradientboostingregressor__n_estimators": [100, 200],
         "gradientboostingregressor__max_depth": [3, 5],
         "gradientboostingregressor__learning_rate": [0.05, 0.1]},
    ),
    "XGBoost": (
        xgb.XGBRegressor(random_state=42, n_jobs=-1),
        {"xgbregressor__n_estimators": [100, 200],
         "xgbregressor__max_depth": [3, 5],
         "xgbregressor__learning_rate": [0.05, 0.1],
         "xgbregressor__subsample": [0.8, 1.0]},
    ),
}

def scores(y_true, y_pred):
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred)),
            "MAPE": float(mean_absolute_percentage_error(y_true, y_pred))}

# ---------------------------------------------------------------- 3. Tune + 4. Evaluate
cv = KFold(n_splits=3, shuffle=True, random_state=42)
results, fitted = [], {}
for name, (estimator, grid) in candidates.items():
    search = GridSearchCV(make_pipeline(preprocessor, estimator), grid,
                          cv=cv, scoring="r2", n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    fitted[name] = best
    row = {"model": name, "cv_r2": float(search.best_score_),
           **{f"train_{k}": v for k, v in scores(y_train, best.predict(X_train)).items()},
           **{f"test_{k}": v for k, v in scores(y_test, best.predict(X_test)).items()},
           "best_params": {k.split("__")[1]: v for k, v in search.best_params_.items()}}
    results.append(row)
    print(f"{name:<17} CV R2={row['cv_r2']:.4f} | test R2={row['test_R2']:.4f} "
          f"RMSE={row['test_RMSE']:.1f} MAPE={row['test_MAPE']:.2%}")

# Select on cross-validation score so the test set stays an unbiased check
best_row = max(results, key=lambda r: r["cv_r2"])
best_name = best_row["model"]
print(f"\nBest model: {best_name} {best_row['best_params']}")

# ---------------------------------------------------------------- 5. Save + register
model_path = OUT_DIR / MODEL_FILE
joblib.dump(fitted[best_name], model_path)
metrics = {"best_model": best_name, "results": results}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

table = "\n".join(
    f"| {r['model']} | {r['cv_r2']:.4f} | {r['test_R2']:.4f} | {r['test_RMSE']:.1f} | "
    f"{r['test_MAE']:.1f} | {r['test_MAPE']:.2%} |" for r in results)
model_card = f"""---
library_name: sklearn
tags: [regression, tabular, sales-forecasting, mlops]
---
# SuperKart Sales Forecast Model

Predicts `Product_Store_Sales_Total` (revenue for one product in one store).
Selected model: **{best_name}** with params `{best_row['best_params']}`.

| Model | CV R2 | Test R2 | Test RMSE | Test MAE | Test MAPE |
|---|---|---|---|---|---|
{table}

Input: the cleaned SuperKart features (see dataset `{DATASET_REPO}`).
The saved object is a full scikit-learn pipeline (scaling + one-hot encoding + model).
"""
(OUT_DIR / "model_card.md").write_text(model_card)

api = HfApi(token=HF_TOKEN)
api.create_repo(repo_id=MODEL_REPO, repo_type="model", private=False, exist_ok=True)
for local, remote in [(model_path, MODEL_FILE),
                      (OUT_DIR / "metrics.json", "metrics.json"),
                      (OUT_DIR / "model_card.md", "README.md")]:
    api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=MODEL_REPO,
                    repo_type="model", commit_message=f"Register {best_name}")
print(f"Registered -> https://huggingface.co/{MODEL_REPO}")
