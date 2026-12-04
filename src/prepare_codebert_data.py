
import pandas as pd
from pathlib import Path

RAW_PATH = "data/raw/commits.parquet"

SPLITS = {
    "train": "data/processed/train.parquet",
    "validation": "data/processed/validation.parquet",
    "test": "data/processed/test.parquet"
}

OUTPUT_DIR = Path("data/codebert")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading raw dataset...")
raw = pd.read_parquet(RAW_PATH)

# Keep only the information CodeBERT needs
raw = raw[["repo", "sha", "subj", "y"]].copy()

# Verify that each commit is uniquely identified
if raw.duplicated(["repo", "sha"]).any():
    raise ValueError("Duplicate repo + sha combinations found in raw dataset!")

print("Raw dataset shape:", raw.shape)

for split_name, split_path in SPLITS.items():

    print(f"\nPreparing {split_name} dataset...")

    split = pd.read_parquet(split_path)

    # Preserve the existing split and its labels
    split = split[["repo", "sha", "y"]].copy()

    # Recover commit messages using repository and commit hash
    merged = split.merge(
        raw,
        on=["repo", "sha"],
        how="left",
        suffixes=("_split", "_raw"),
        validate="one_to_one",
        indicator=True
    )

    # Verify every commit was matched
    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        raise ValueError(
            f"{unmatched.sum()} commits could not be matched "
            f"in the {split_name} dataset!"
        )

    # Verify labels are identical
    if not (merged["y_split"] == merged["y_raw"]).all():
        raise ValueError(f"Label mismatch in {split_name} dataset!")

    result = merged[["repo", "sha", "subj", "y_split"]].copy()
    result = result.rename(columns={"y_split": "y"})

    # Check missing commit messages
    missing_messages = result["subj"].isna().sum()
    empty_messages = result["subj"].fillna("").str.strip().eq("").sum()

    output_path = OUTPUT_DIR / f"{split_name}_codebert.parquet"
    result.to_parquet(output_path, index=False)

    print("Saved:", output_path)
    print("Shape:", result.shape)
    print("Missing messages:", missing_messages)
    print("Empty messages:", empty_messages)
    print("Positive labels:", (result["y"] == 1).sum())
    print("Negative labels:", (result["y"] == 0).sum())

print("\nAll CodeBERT datasets prepared successfully!")
