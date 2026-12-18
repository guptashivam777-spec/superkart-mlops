"""
Step 1 - Data registration
Creates (or reuses) a public dataset repo on the Hugging Face Hub and uploads
the raw SuperKart file from the local data/ folder.
"""
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]          # project root
DATA_FILE = ROOT / "data" / "SuperKart.csv"

HF_USER = os.getenv("HF_USER", "your-hf-username")
DATASET_REPO = f"{HF_USER}/superkart-sales-dataset"

api = HfApi(token=os.getenv("HF_TOKEN"))

# exist_ok=True makes the step safe to re-run in CI
api.create_repo(repo_id=DATASET_REPO, repo_type="dataset", private=False, exist_ok=True)
print(f"Dataset repo ready: {DATASET_REPO}")

api.upload_file(
    path_or_fileobj=str(DATA_FILE),
    path_in_repo="SuperKart.csv",
    repo_id=DATASET_REPO,
    repo_type="dataset",
    commit_message="Register raw SuperKart dataset",
)
print(f"Uploaded {DATA_FILE.name} -> https://huggingface.co/datasets/{DATASET_REPO}")
