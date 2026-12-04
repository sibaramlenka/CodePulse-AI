
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FEATURES = [
    "nfiles",
    "la",
    "ld",
    "hunks",
    "ndirs",
    "nexts",
    "a_prior_n",
    "a_days",
    "msg_len"
]

# Potentially leaked feature removed
UNSAFE_FEATURES = ["a_prior_rate"]

def transform_features(df):
    df = df.copy()

    # Remove potentially leaked feature
    df = df.drop(columns=UNSAFE_FEATURES)

    # Apply log1p to skewed features
    for column in LOG_FEATURES:
        if (df[column] < 0).any():
            raise ValueError(f"Negative values found in {column}")

        df[column] = np.log1p(df[column])

    # Extract time-based features
    commit_time = pd.to_datetime(
        df["t"], unit="s", utc=True
    )

    df["commit_hour"] = commit_time.dt.hour
    df["commit_day"] = commit_time.dt.day_of_week

    # Remove identifiers and timestamp from model inputs
    df = df.drop(columns=["repo", "sha", "t"])

    return df

for split in ["train", "validation", "test"]:

    print(f"\nProcessing {split} dataset...")

    input_path = INPUT_DIR / f"{split}.parquet"
    df = pd.read_parquet(input_path)

    # Save identifiers separately for reliable alignment
    keys = df[["repo", "sha", "y"]].copy()

    # Verify unique commit identifiers
    if keys.duplicated(subset=["repo", "sha"]).any():
        raise ValueError(f"Duplicate commit identifiers in {split}")

    transformed = transform_features(df)

    # Verify row counts and labels remain aligned
    assert len(keys) == len(transformed)
    assert keys["y"].reset_index(drop=True).equals(
        transformed["y"].reset_index(drop=True)
    )
    assert "a_prior_rate" not in transformed.columns

    # Save numerical features
    feature_path = OUTPUT_DIR / f"{split}_features.parquet"
    transformed.to_parquet(feature_path, index=False)

    # Save commit identifiers separately
    key_path = OUTPUT_DIR / f"{split}_feature_keys.parquet"
    keys.to_parquet(key_path, index=False)

    print("Feature shape:", transformed.shape)
    print("Key shape:", keys.shape)
    print("Saved features:", feature_path)
    print("Saved keys:", key_path)

print("\nFeature engineering completed successfully!")