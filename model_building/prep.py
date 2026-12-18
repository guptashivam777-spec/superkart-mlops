"""
Step 2 - Data preparation
Loads the raw data from the Hugging Face dataset repo, cleans it, splits it
into train/test, saves both locally and uploads them back to the same repo.
"""
import os
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

HF_USER = os.getenv("HF_USER", "your-hf-username")
HF_TOKEN = os.getenv("HF_TOKEN")
DATASET_REPO = f"{HF_USER}/superkart-sales-dataset"

TARGET = "Product_Store_Sales_Total"
REFERENCE_YEAR = 2025          # used to turn establishment year into store age

# ---------------------------------------------------------------- 1. Load
raw_path = hf_hub_download(repo_id=DATASET_REPO, filename="SuperKart.csv",
                           repo_type="dataset", token=HF_TOKEN)
df = pd.read_csv(raw_path)
print(f"Loaded raw data from HF: {df.shape[0]} rows x {df.shape[1]} cols")

# ---------------------------------------------------------------- 2. Clean
before = len(df)
df = df.drop_duplicates()
print(f"Duplicates removed: {before - len(df)}")
print(f"Missing values: {int(df.isna().sum().sum())}")

# 'reg' is a data-entry variant of 'Regular'
df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({"reg": "Regular"})

# Store age is easier for a model to use than a calendar year
df["Store_Age"] = REFERENCE_YEAR - df["Store_Establishment_Year"]

# Product_Id  -> unique per row, carries no signal
# Store_Id    -> 1:1 with Store_Type (only 4 stores), so it is redundant
# Store_Establishment_Year -> replaced by Store_Age
df = df.drop(columns=["Product_Id", "Store_Id", "Store_Establishment_Year"])
print(f"Cleaned data: {df.shape[0]} rows x {df.shape[1]} cols")
print("Columns:", list(df.columns))

# ---------------------------------------------------------------- 3. Split + save
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
DATA_DIR.mkdir(exist_ok=True)
train_df.to_csv(DATA_DIR / "train.csv", index=False)
test_df.to_csv(DATA_DIR / "test.csv", index=False)
print(f"Train: {train_df.shape}, Test: {test_df.shape} (saved to {DATA_DIR})")

# ---------------------------------------------------------------- 4. Upload back
api = HfApi(token=HF_TOKEN)
for name in ["train.csv", "test.csv"]:
    api.upload_file(path_or_fileobj=str(DATA_DIR / name), path_in_repo=name,
                    repo_id=DATASET_REPO, repo_type="dataset",
                    commit_message=f"Add processed {name}")
    print(f"Uploaded {name} -> {DATASET_REPO}")
