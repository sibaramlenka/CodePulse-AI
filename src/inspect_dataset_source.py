
from huggingface_hub import hf_hub_download
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "data" / "source"
SOURCE_DIR.mkdir(parents=True, exist_ok=True)

repo_id = "amazeng-co/git-jit-defects"

for filename in ["build.py", "benchmark.py", "repos.txt"]:
    print(f"Downloading {filename}...")

    downloaded_file = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset"
    )

    destination = SOURCE_DIR / filename
    shutil.copy2(downloaded_file, destination)

    print(f"Saved: {destination}")

print("\nDataset source files downloaded successfully!")
