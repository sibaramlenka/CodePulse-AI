
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# 1. Project paths
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "commits.parquet"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
df = pd.read_parquet(RAW_PATH)

# 3. Select initial candidate features
FEATURES = [
    "nfiles",
    "la",
    "ld",
    "hunks",
    "ndirs",
    "nexts",
    "test_ratio",
    "a_prior_n",
    "a_prior_rate",
    "a_days",
    "msg_len",
    "msg_ref"
]

TARGET = "y"

# Keep identifiers only for auditing, never as model inputs
metadata = df[["repo", "sha","t"]].copy()

# 4. Prepare model dataset
X = df[FEATURES].copy()
y = df[TARGET].copy()
groups = df["repo"].copy()

# 5. First split: 15% repositories for testing
first_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    first_split.split(X, y, groups=groups)
)

# 6. Second split: approximately 15% overall for validation
X_train_val = X.iloc[train_val_idx]
y_train_val = y.iloc[train_val_idx]
groups_train_val = groups.iloc[train_val_idx]

second_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.1765,
    random_state=42
)

train_relative_idx, val_relative_idx = next(
    second_split.split(
        X_train_val,
        y_train_val,
        groups=groups_train_val
    )
)

train_idx = train_val_idx[train_relative_idx]
val_idx = train_val_idx[val_relative_idx]

# 7. Build final split datasets
train_df = pd.concat(
    [metadata.iloc[train_idx], X.iloc[train_idx], y.iloc[train_idx]],
    axis=1
)

val_df = pd.concat(
    [metadata.iloc[val_idx], X.iloc[val_idx], y.iloc[val_idx]],
    axis=1
)

test_df = pd.concat(
    [metadata.iloc[test_idx], X.iloc[test_idx], y.iloc[test_idx]],
    axis=1
)

# 8. Check repository overlap
train_repos = set(train_df["repo"])
val_repos = set(val_df["repo"])
test_repos = set(test_df["repo"])

assert train_repos.isdisjoint(val_repos)
assert train_repos.isdisjoint(test_repos)
assert val_repos.isdisjoint(test_repos)

# 9. Save datasets
train_df.to_parquet(OUTPUT_DIR / "train.parquet", index=False)
val_df.to_parquet(OUTPUT_DIR / "validation.parquet", index=False)
test_df.to_parquet(OUTPUT_DIR / "test.parquet", index=False)

# 10. Display split information
for name, data in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(f"\n{name} DATASET")
    print("Commits:", len(data))
    print("Repositories:", data["repo"].nunique())
    print("Bug distribution:")
    print(data["y"].value_counts())
    print("Bug percentage:", round(data["y"].mean() * 100, 2), "%")

print("\nRepository overlap check: PASSED")
print("\nAll three datasets saved successfully!")
