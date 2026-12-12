
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_PATH = ROOT / "data" / "processed" / "test.parquet"
FEATURE_KEYS_PATH = ROOT / "data" / "features" / "test_feature_keys.parquet"
FEATURES_PATH = ROOT / "data" / "features" / "test_features.parquet"
CODEBERT_PATH = ROOT / "data" / "codebert" / "test_codebert.parquet"
HYBRID_PATH = ROOT / "data" / "hybrid" / "test_hybrid.parquet"

TOKENIZED_PATH = ROOT / "data" / "codebert" / "tokenized" / "test"

X_TEST_PATH = ROOT / "data" / "hybrid" / "final" / "X_test.npy"
Y_TEST_PATH = ROOT / "data" / "hybrid" / "final" / "y_test.npy"


# ============================================================
# EXPECTED FEATURE CONFIGURATION
# ============================================================

NUMERIC_COLUMNS = [
    "nfiles",
    "la",
    "ld",
    "hunks",
    "ndirs",
    "nexts",
    "test_ratio",
    "a_prior_n",
    "a_days",
    "msg_len",
    "msg_ref",
    "commit_hour",
    "commit_day",
]

CODEBERT_DIMENSION = 768
EXPECTED_HYBRID_DIMENSION = CODEBERT_DIMENSION + len(NUMERIC_COLUMNS)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file or directory not found: {path}"
        )


def require_columns(df, columns, dataset_name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


def verify(condition, message):
    if not condition:
        raise ValueError(f"FAILED: {message}")

    print(f"PASSED: {message}")


# ============================================================
# START VERIFICATION
# ============================================================

print(
    "\n========== CODEPULSE AI: DATA ALIGNMENT VERIFICATION =========="
)


# ============================================================
# CHECK INPUT PATHS
# ============================================================

input_paths = [
    PROCESSED_PATH,
    FEATURE_KEYS_PATH,
    FEATURES_PATH,
    CODEBERT_PATH,
    HYBRID_PATH,
    TOKENIZED_PATH,
    X_TEST_PATH,
    Y_TEST_PATH,
]

for path in input_paths:
    require_file(path)

print("All required input paths exist.")


# ============================================================
# LOAD DATASETS
# ============================================================

processed = pd.read_parquet(PROCESSED_PATH)
feature_keys = pd.read_parquet(FEATURE_KEYS_PATH)
feature_test = pd.read_parquet(FEATURES_PATH)
codebert = pd.read_parquet(CODEBERT_PATH)
hybrid = pd.read_parquet(HYBRID_PATH)

X_test = np.load(X_TEST_PATH, mmap_mode="r")
y_test = np.load(Y_TEST_PATH)

tokenized = load_from_disk(str(TOKENIZED_PATH))


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

require_columns(
    processed,
    ["repo", "sha", "y"],
    "Processed test data",
)

require_columns(
    feature_keys,
    ["repo", "sha", "y"],
    "Feature keys",
)

require_columns(
    codebert,
    ["repo", "sha", "y"],
    "CodeBERT test data",
)

require_columns(
    hybrid,
    ["repo", "sha", "y"] + NUMERIC_COLUMNS,
    "Hybrid metadata",
)

require_columns(
    feature_test,
    ["y"] + NUMERIC_COLUMNS,
    "Numerical feature data",
)


# ============================================================
# VERIFY ROW COUNTS
# ============================================================

print("\n========== ROW COUNT CHECK ==========")

reference_count = len(processed)

datasets = {
    "Feature keys": feature_keys,
    "Feature test": feature_test,
    "CodeBERT": codebert,
    "Hybrid": hybrid,
}

print("Processed:", len(processed))

for name, df in datasets.items():
    print(f"{name}:", len(df))

print("X_test:", X_test.shape[0])
print("y_test:", len(y_test))
print("Tokenized CodeBERT:", len(tokenized))

verify(
    all(len(df) == reference_count for df in datasets.values()),
    "All tabular datasets have matching row counts.",
)

verify(
    X_test.ndim == 2 and X_test.shape[0] == reference_count,
    "Hybrid feature matrix has the expected row count.",
)

verify(
    y_test.ndim == 1 and len(y_test) == reference_count,
    "Hybrid label array has the expected row count.",
)

verify(
    len(tokenized) == reference_count,
    "Tokenized CodeBERT dataset has the expected row count.",
)


# ============================================================
# VERIFY COMMIT IDENTITY AND ORDER
# ============================================================

print("\n========== COMMIT IDENTITY ALIGNMENT ==========")

reference_identity = (
    processed[["repo", "sha"]]
    .reset_index(drop=True)
)

identity_datasets = {
    "Feature keys": feature_keys,
    "CodeBERT": codebert,
    "Hybrid": hybrid,
}

for name, df in identity_datasets.items():

    current_identity = (
        df[["repo", "sha"]]
        .reset_index(drop=True)
    )

    verify(
        reference_identity.equals(current_identity),
        f"{name} commit identities and ordering match.",
    )

verify(
    not reference_identity.isnull().any().any(),
    "Commit identities contain no missing values.",
)

verify(
    not reference_identity.duplicated().any(),
    "Repository and SHA combinations are unique.",
)


# ============================================================
# VERIFY LABEL ALIGNMENT
# ============================================================

print("\n========== LABEL ALIGNMENT ==========")

reference_labels = processed["y"].to_numpy()

for name, df in {
    "Feature keys": feature_keys,
    "Feature test": feature_test,
    "CodeBERT": codebert,
    "Hybrid": hybrid,
}.items():

    verify(
        np.array_equal(reference_labels, df["y"].to_numpy()),
        f"{name} labels match processed test labels.",
    )

verify(
    np.array_equal(reference_labels, y_test),
    "Hybrid y_test labels match processed test labels.",
)

tokenized_labels = np.asarray(tokenized["labels"])

verify(
    np.array_equal(reference_labels, tokenized_labels),
    "Tokenized CodeBERT labels match processed test labels.",
)

verify(
    np.isin(reference_labels, [0, 1]).all(),
    "Test labels contain only binary values.",
)


# ============================================================
# VERIFY HYBRID FEATURE DIMENSIONS
# ============================================================

print("\n========== HYBRID FEATURE DIMENSION CHECK ==========")

print("CodeBERT dimensions:", CODEBERT_DIMENSION)
print("Numerical dimensions:", len(NUMERIC_COLUMNS))
print("Expected hybrid dimensions:", EXPECTED_HYBRID_DIMENSION)
print("Actual hybrid matrix shape:", X_test.shape)

verify(
    X_test.shape[1] == EXPECTED_HYBRID_DIMENSION,
    "Hybrid matrix contains exactly 781 features.",
)


# ============================================================
# VERIFY NUMERICAL FEATURE ALIGNMENT
# ============================================================

print("\n========== NUMERICAL FEATURE ALIGNMENT ==========")

expected_features = feature_test[
    NUMERIC_COLUMNS
].to_numpy(dtype=np.float64)

hybrid_metadata_features = hybrid[
    NUMERIC_COLUMNS
].to_numpy(dtype=np.float64)

actual_features = np.asarray(
    X_test[:, CODEBERT_DIMENSION:],
    dtype=np.float64,
)

verify(
    expected_features.shape == actual_features.shape,
    "Numerical feature dimensions match.",
)

verify(
    np.allclose(
        actual_features,
        expected_features,
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    ),
    "Numerical features match the saved hybrid feature matrix.",
)

verify(
    np.allclose(
        actual_features,
        hybrid_metadata_features,
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    ),
    "Numerical features match hybrid metadata.",
)


# ============================================================
# DISPLAY SAMPLE
# ============================================================

print("\n========== COMMIT METADATA SAMPLE ==========")

print(
    processed[["repo", "sha", "y"]]
    .head(5)
    .to_string(index=False)
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("SUCCESS: ALL DATA ALIGNMENT CHECKS PASSED.")
print("=" * 65)
