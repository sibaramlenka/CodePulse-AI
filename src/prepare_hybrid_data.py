
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "features"
CODEBERT_DIR = ROOT / "data" / "codebert"
OUTPUT_DIR = ROOT / "data" / "hybrid"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for split in ["train", "validation", "test"]:

    print(f"\nProcessing {split}...")

    # Load commit identifiers
    keys = pd.read_parquet(
        FEATURE_DIR / f"{split}_feature_keys.parquet"
    )

    # Load numerical features
    features = pd.read_parquet(
        FEATURE_DIR / f"{split}_features.parquet"
    )

    # Load CodeBERT commit messages
    codebert = pd.read_parquet(
        CODEBERT_DIR / f"{split}_codebert.parquet"
    )

    # Restore identifiers to numerical features
    numerical = pd.concat(
        [
            keys[["repo", "sha"]].reset_index(drop=True),
            features.reset_index(drop=True)
        ],
        axis=1
    )

    # Verify labels
    assert numerical["y"].equals(codebert["y"])

    # Merge using actual commit identifiers
    hybrid = codebert.merge(
        numerical,
        on=["repo", "sha", "y"],
        how="inner",
        validate="one_to_one"
    )

    # Verify every commit was matched
    assert len(hybrid) == len(codebert)
    assert len(hybrid) == len(numerical)

    # Save merged dataset
    output_path = OUTPUT_DIR / f"{split}_hybrid.parquet"
    hybrid.to_parquet(output_path, index=False)

    print("CodeBERT rows:", len(codebert))
    print("Numerical rows:", len(numerical))
    print("Hybrid rows:", len(hybrid))
    print("Columns:", len(hybrid.columns))
    print("Saved:", output_path)

print("\nAll hybrid datasets created successfully!")
