"""
Step 4 - Hosting
Creates (or reuses) a public Docker Space on Hugging Face, tells it which model
repo to load, and pushes every file in deployment/ to it. The Space rebuilds
automatically after each push.
"""
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

HF_USER = os.getenv("HF_USER", "your-hf-username")
SPACE_REPO = f"{HF_USER}/superkart-sales-forecast"
MODEL_REPO = f"{HF_USER}/superkart-sales-model"

api = HfApi(token=os.getenv("HF_TOKEN"))
api.create_repo(repo_id=SPACE_REPO, repo_type="space", space_sdk="docker",
                private=False, exist_ok=True)

# The app reads MODEL_REPO from the environment
api.add_space_variable(repo_id=SPACE_REPO, key="MODEL_REPO", value=MODEL_REPO)

api.upload_folder(
    folder_path=str(ROOT / "deployment"),
    repo_id=SPACE_REPO,
    repo_type="space",
    path_in_repo="",
    commit_message="Deploy SuperKart Streamlit app",
)
print(f"Deployed -> https://huggingface.co/spaces/{SPACE_REPO}")
