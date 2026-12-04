
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "data" / "features"
HYBRID_DIR = ROOT / "data" / "hybrid"
EMBEDDING_DIR = HYBRID_DIR / "embeddings"

OUTPUT_DIR = HYBRID_DIR / "final"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

for split in SPLITS:

    print(f"\nProcessing {split}...")

    # Load commit keys
    keys = pd.read_parquet(
        FEATURE_DIR / f"{split}_feature_keys.parquet"
    )

    # Load numerical features
    numerical = pd.read_parquet(
        FEATURE_DIR / f"{split}_features.parquet"
    )

    # Load merged dataset containing CodeBERT commit records
    hybrid = pd.read_parquet(
        HYBRID_DIR / f"{split}_hybrid.parquet"
    )

    # Load CodeBERT embeddings
    embeddings = np.load(
        EMBEDDING_DIR / f"{split}_embeddings.npy"
    )

    # Verify row counts
    assert len(keys) == len(numerical) == len(hybrid)
    assert embeddings.shape == (len(hybrid), 768)

    # Verify commit identifiers and labels
    assert keys["repo"].reset_index(drop=True).equals(
        hybrid["repo"].reset_index(drop=True)
    )

    assert keys["sha"].reset_index(drop=True).equals(
        hybrid["sha"].reset_index(drop=True)
    )

    assert keys["y"].reset_index(drop=True).equals(
        hybrid["y"].reset_index(drop=True)
    )

    assert numerical["y"].reset_index(drop=True).equals(
        hybrid["y"].reset_index(drop=True)
    )

    # Select only the 13 numerical input features
    numeric_columns = [
        col for col in numerical.columns if col != "y"
    ]

    X_numeric = numerical[numeric_columns].to_numpy(
        dtype=np.float32
    )

    # Combine CodeBERT and numerical features
    X_hybrid = np.concatenate(
        [embeddings.astype(np.float32), X_numeric],
        axis=1
    )

    # Extract target labels
    y = hybrid["y"].to_numpy(dtype=np.int64)

    # Verify final dimensions
    assert X_hybrid.shape == (len(hybrid), 781)
    assert len(y) == len(hybrid)
    assert np.isfinite(X_hybrid).all()

    # Save model-ready arrays
    np.save(
        OUTPUT_DIR / f"X_{split}.npy",
        X_hybrid
    )

    np.save(
        OUTPUT_DIR / f"y_{split}.npy",
        y
    )

    print("Commits:", len(hybrid))
    print("CodeBERT features:", embeddings.shape[1])
    print("Numerical features:", len(numeric_columns))
    print("Total features:", X_hybrid.shape[1])
    print("Target shape:", y.shape)
    print("Positive labels:", int(y.sum()))
    print("Saved successfully!")

print("\nAll hybrid feature datasets created successfully!")
