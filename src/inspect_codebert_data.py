import pandas as pd

FILES = {
    "train": "data/processed/train.parquet",
    "validation": "data/processed/validation.parquet",
    "test": "data/processed/test.parquet"
}

for split, path in FILES.items():
    df = pd.read_parquet(path)

    print(f"\n{'=' * 45}")
    print(f"{split.upper()} DATASET")
    print("=" * 45)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    print("\nTarget distribution:")
    print(df["y"].value_counts())

    if "subj" in df.columns:
        print("\nSample commit messages:")
        print(df["subj"].head(5).to_string(index=False))
    else:
        print("\nWARNING: subj column not found!")