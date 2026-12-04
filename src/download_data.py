
from huggingface_hub import hf_hub_download
from pathlib import Path
import shutil

# Project root directory
ROOT = Path(__file__).resolve().parent.parent

# Dataset destination
DATA_DIR = ROOT / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading CodePulse dataset...")

# Download the dataset file
downloaded_file = hf_hub_download(
    repo_id="amazeng-co/git-jit-defects",
    filename="commits.parquet",
    repo_type="dataset"
)

# Copy into our project
destination = DATA_DIR / "commits.parquet"
shutil.copy2(downloaded_file, destination)

print("Dataset downloaded successfully!")
print("Saved at:", destination)