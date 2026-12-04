
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
)

# Project paths
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "corrected" / "xgboost.joblib"
FEATURE_COLUMNS_PATH = ROOT / "models" / "corrected" / "feature_columns.joblib"
TEST_PATH = ROOT / "data" / "features" / "test_features.parquet"

REPORT_DIR = ROOT / "reports" / "corrected"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Frozen validation threshold - do not tune using test data
THRESHOLD = 0.6455351710319519

# Load model and feature columns
model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

# Load untouched test dataset
test_df = pd.read_parquet(TEST_PATH)

X_test = test_df[feature_columns]
y_test = test_df["y"]

# Generate predictions
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= THRESHOLD).astype(int)

# Calculate metrics
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
pr_auc = average_precision_score(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)
accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

# Prepare report
report = f"""
CODEPULSE AI - FINAL TEST EVALUATION
====================================

Model: Corrected XGBoost
Threshold: {THRESHOLD:.10f}

Test samples: {len(y_test)}
Positive samples: {int(y_test.sum())}
Negative samples: {int((y_test == 0).sum())}

METRICS
-------
Accuracy:  {accuracy:.4f}
Precision: {precision:.4f}
Recall:    {recall:.4f}
F1 Score:  {f1:.4f}
PR-AUC:    {pr_auc:.4f}
ROC-AUC:   {roc_auc:.4f}

CONFUSION MATRIX
----------------
{cm}

CLASSIFICATION REPORT
---------------------
{classification_report(y_test, y_pred, zero_division=0)}
"""

print(report)

# Save final report
report_path = REPORT_DIR / "test_evaluation.txt"
report_path.write_text(report, encoding="utf-8")

# Save individual test predictions for later analysis
predictions = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": y_pred,
    "risk_probability": y_prob,
})

predictions.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False,
)

print(f"Report saved to: {report_path}")
print(f"Predictions saved to: {REPORT_DIR / 'test_predictions.csv'}")
