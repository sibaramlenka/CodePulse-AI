
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "hybrid" / "final"
METADATA_PATH = ROOT / "data" / "hybrid" / "test_hybrid.parquet"

MODEL_DIR = ROOT / "models" / "hybrid_early_stopping"
REPORT_DIR = ROOT / "reports" / "hybrid_early_stopping"

MODEL_PATH = MODEL_DIR / "hybrid_xgboost_early_stopping.joblib"
THRESHOLD_PATH = MODEL_DIR / "best_threshold.npy"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\n========== CODEPULSE AI: HYBRID TEST EVALUATION ==========")

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

metadata = pd.read_parquet(METADATA_PATH)

print("Test feature shape:", X_test.shape)
print("Test label shape:", y_test.shape)
print("Metadata shape:", metadata.shape)


# ============================================================
# VALIDATE TEST DATA
# ============================================================

if X_test.ndim != 2:
    raise ValueError("X_test must be a two-dimensional feature matrix.")

if y_test.ndim != 1:
    raise ValueError("y_test must be a one-dimensional label array.")

if len(X_test) != len(y_test):
    raise ValueError("Test features and labels have different row counts.")

if len(metadata) != len(X_test):
    raise ValueError("Test metadata and feature rows do not match.")

required_metadata = {"repo", "sha", "y"}

missing_columns = required_metadata - set(metadata.columns)

if missing_columns:
    raise ValueError(f"Missing metadata columns: {missing_columns}")

if not np.array_equal(metadata["y"].to_numpy(), y_test):
    raise ValueError("Metadata labels do not match test labels.")

if not np.isin(y_test, [0, 1]).all():
    raise ValueError("Test labels must contain only 0 and 1.")

if metadata[["repo", "sha"]].isnull().any().any():
    raise ValueError("Test metadata contains missing repository or SHA values.")

if metadata.duplicated(subset=["repo", "sha"]).any():
    raise ValueError("Duplicate repository and SHA combinations found.")

print("\nTest data validation passed.")


# ============================================================
# LOAD MODEL AND VALIDATION-SELECTED THRESHOLD
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not THRESHOLD_PATH.exists():
    raise FileNotFoundError(f"Threshold file not found: {THRESHOLD_PATH}")

model = joblib.load(MODEL_PATH)
threshold = float(np.load(THRESHOLD_PATH))

if not 0 <= threshold <= 1:
    raise ValueError("Decision threshold must be between 0 and 1.")

if X_test.shape[1] != 781:
    raise ValueError(
        f"Expected 781 hybrid features, received {X_test.shape[1]}."
    )

print("\nLoaded model:", MODEL_PATH.name)
print("Validation-selected threshold:", threshold)


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

y_prob = model.predict_proba(X_test)[:, 1]

if not np.isfinite(y_prob).all():
    raise ValueError("Model predictions contain NaN or infinite values.")

if not np.all((y_prob >= 0) & (y_prob <= 1)):
    raise ValueError("Model probabilities must be between 0 and 1.")

y_pred = (y_prob >= threshold).astype(int)


# ============================================================
# SAVE COMMIT-LEVEL PREDICTIONS
# ============================================================

prediction_report = metadata[["repo", "sha"]].copy()

prediction_report["actual"] = y_test
prediction_report["predicted"] = y_pred
prediction_report["risk_probability"] = y_prob

prediction_path = REPORT_DIR / "test_predictions.csv"

prediction_report.to_csv(prediction_path, index=False)

print("\nCommit-level predictions saved to:")
print(prediction_path)


# ============================================================
# CALCULATE TEST METRICS
# ============================================================

metrics = {
    "test_pr_auc": float(average_precision_score(y_test, y_prob)),
    "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
    "test_precision": float(
        precision_score(y_test, y_pred, zero_division=0)
    ),
    "test_recall": float(
        recall_score(y_test, y_pred, zero_division=0)
    ),
    "test_f1_score": float(
        f1_score(y_test, y_pred, zero_division=0)
    ),
    "test_accuracy": float(
        accuracy_score(y_test, y_pred)
    ),
    "decision_threshold": threshold,
}

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n========== TEST RESULTS ==========")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

report_text = classification_report(
    y_test,
    y_pred,
    target_names=["Non-bug-inducing", "Bug-inducing"],
    zero_division=0,
)

print(report_text)


# ============================================================
# SAVE EVALUATION REPORT
# ============================================================

results = {
    "metrics": metrics,
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(
        y_test,
        y_pred,
        target_names=["Non-bug-inducing", "Bug-inducing"],
        output_dict=True,
        zero_division=0,
    ),
}

output_path = REPORT_DIR / "test_results.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)


# ============================================================
# COMPLETION
# ============================================================

print("\nTest results saved to:")
print(output_path)

print("\nEvaluation completed successfully.")
print("Total test commits:", len(prediction_report))
print("Total features:", X_test.shape[1])
print("Decision threshold:", threshold)
