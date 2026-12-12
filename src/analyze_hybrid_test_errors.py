
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = ROOT / "data" / "hybrid" / "test_hybrid.parquet"

PREDICTIONS_PATH = (
    ROOT / "reports" / "hybrid_early_stopping" / "test_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports" / "hybrid_early_stopping"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("\n========== CODEPULSE AI: HYBRID ERROR ANALYSIS ==========")

for path in [METADATA_PATH, PREDICTIONS_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

metadata = pd.read_parquet(METADATA_PATH)
predictions = pd.read_csv(PREDICTIONS_PATH)

print("Metadata shape:", metadata.shape)
print("Predictions shape:", predictions.shape)


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_metadata = {
    "repo", "sha", "subj", "y",
    "nfiles", "la", "ld", "hunks",
    "test_ratio", "a_prior_n", "a_days",
    "msg_len", "msg_ref",
}

required_predictions = {
    "repo", "sha", "actual", "predicted", "risk_probability",
}

missing_metadata = required_metadata - set(metadata.columns)
missing_predictions = required_predictions - set(predictions.columns)

if missing_metadata:
    raise ValueError(f"Missing metadata columns: {missing_metadata}")

if missing_predictions:
    raise ValueError(f"Missing prediction columns: {missing_predictions}")


# ============================================================
# VALIDATE ROW COUNTS
# ============================================================

if len(metadata) != len(predictions):
    raise ValueError("Metadata and prediction row counts do not match.")

if metadata.empty:
    raise ValueError("Test metadata is empty.")


# ============================================================
# VALIDATE COMMIT IDENTITY AND ORDER
# ============================================================

metadata_identity = metadata[["repo", "sha"]].reset_index(drop=True)
prediction_identity = predictions[["repo", "sha"]].reset_index(drop=True)

if metadata_identity.isnull().any().any():
    raise ValueError("Metadata contains missing repository or SHA values.")

if prediction_identity.isnull().any().any():
    raise ValueError("Predictions contain missing repository or SHA values.")

if not metadata_identity.equals(prediction_identity):
    raise ValueError(
        "Commit identity or row order mismatch between metadata "
        "and predictions."
    )

if metadata_identity.duplicated().any():
    raise ValueError("Duplicate repository and SHA combinations found.")

print("Commit identity and row order verified.")


# ============================================================
# VALIDATE LABELS, PREDICTIONS AND PROBABILITIES
# ============================================================

actual = predictions["actual"].to_numpy()
predicted = predictions["predicted"].to_numpy()

if not np.isin(actual, [0, 1]).all():
    raise ValueError("Actual labels must contain only 0 or 1.")

if not np.isin(predicted, [0, 1]).all():
    raise ValueError("Predicted labels must contain only 0 or 1.")

metadata_labels = metadata["y"].to_numpy()

if not np.array_equal(metadata_labels, actual):
    raise ValueError("Actual labels do not match metadata labels.")

probabilities = pd.to_numeric(
    predictions["risk_probability"],
    errors="coerce",
).to_numpy(dtype=float)

if not np.isfinite(probabilities).all():
    raise ValueError("Risk probabilities contain invalid values.")

if not np.all((probabilities >= 0) & (probabilities <= 1)):
    raise ValueError("Risk probabilities must be between 0 and 1.")

print("Label and prediction validation passed.")


# ============================================================
# COMBINE METADATA AND PREDICTIONS
# ============================================================

df = metadata.copy()

df["actual"] = actual.astype(int)
df["predicted"] = predicted.astype(int)
df["risk_probability"] = probabilities


# ============================================================
# IDENTIFY CLASSIFICATION OUTCOMES
# ============================================================

true_positives = df[
    (df["actual"] == 1) & (df["predicted"] == 1)
].copy()

true_negatives = df[
    (df["actual"] == 0) & (df["predicted"] == 0)
].copy()

false_positives = df[
    (df["actual"] == 0) & (df["predicted"] == 1)
].copy()

false_negatives = df[
    (df["actual"] == 1) & (df["predicted"] == 0)
].copy()


# ============================================================
# SELECT REPORT COLUMNS
# ============================================================

report_columns = [
    "repo", "sha", "subj",
    "actual", "predicted", "risk_probability",
    "nfiles", "la", "ld", "hunks",
    "test_ratio", "a_prior_n", "a_days",
    "msg_len", "msg_ref",
]


# ============================================================
# SAVE FALSE-POSITIVE REPORT
# ============================================================

fp_path = OUTPUT_DIR / "hybrid_false_positives.csv"

false_positives[report_columns].sort_values(
    "risk_probability",
    ascending=False,
).to_csv(fp_path, index=False)


# ============================================================
# SAVE FALSE-NEGATIVE REPORT
# ============================================================

fn_path = OUTPUT_DIR / "hybrid_false_negatives.csv"

false_negatives[report_columns].sort_values(
    "risk_probability",
    ascending=True,
).to_csv(fn_path, index=False)


# ============================================================
# REPOSITORY-WISE PERFORMANCE ANALYSIS
# ============================================================

repository_rows = []

for repo, group in df.groupby("repo", sort=True):

    y_true = group["actual"].to_numpy()
    y_pred = group["predicted"].to_numpy()

    fp_count = int(((y_true == 0) & (y_pred == 1)).sum())
    fn_count = int(((y_true == 1) & (y_pred == 0)).sum())

    repository_rows.append({
        "repo": repo,
        "samples": len(group),
        "actual_positive": int(y_true.sum()),
        "predicted_positive": int(y_pred.sum()),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "false_positives": fp_count,
        "false_negatives": fn_count,
        "total_errors": fp_count + fn_count,
    })

repository_report = pd.DataFrame(repository_rows)

repository_report = repository_report.sort_values(
    ["f1", "total_errors"],
    ascending=[True, False],
)

repository_report_path = OUTPUT_DIR / "repository_error_analysis.csv"

repository_report.to_csv(repository_report_path, index=False)


# ============================================================
# DISPLAY CLASSIFICATION SUMMARY
# ============================================================

print("\n========== CLASSIFICATION SUMMARY ==========")

print("Total test commits:", len(df))
print("True positives:", len(true_positives))
print("True negatives:", len(true_negatives))
print("False positives:", len(false_positives))
print("False negatives:", len(false_negatives))

print("\nConfusion matrix:")
print(confusion_matrix(actual, predicted, labels=[0, 1]))


# ============================================================
# DISPLAY FALSE POSITIVES BY REPOSITORY
# ============================================================

print("\n========== FALSE POSITIVES BY REPOSITORY ==========")

if false_positives.empty:
    print("No false positives found.")
else:
    print(
        false_positives.groupby("repo")
        .size()
        .sort_values(ascending=False)
        .to_string()
    )


# ============================================================
# DISPLAY FALSE NEGATIVES BY REPOSITORY
# ============================================================

print("\n========== FALSE NEGATIVES BY REPOSITORY ==========")

if false_negatives.empty:
    print("No false negatives found.")
else:
    print(
        false_negatives.groupby("repo")
        .size()
        .sort_values(ascending=False)
        .to_string()
    )


# ============================================================
# DISPLAY REPOSITORY PERFORMANCE
# ============================================================

print("\n========== REPOSITORY-WISE PERFORMANCE ==========")

display_columns = [
    "repo",
    "samples",
    "actual_positive",
    "predicted_positive",
    "precision",
    "recall",
    "f1",
    "false_positives",
    "false_negatives",
]

print(
    repository_report[display_columns]
    .to_string(index=False, float_format=lambda value: f"{value:.4f}")
)


# ============================================================
# COMPLETION
# ============================================================

print("\n========== REPORTS SAVED ==========")
print(fp_path)
print(fn_path)
print(repository_report_path)

print("\nHybrid error analysis completed successfully.")
