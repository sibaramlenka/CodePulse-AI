
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    average_precision_score,
    roc_auc_score,
    log_loss,
)

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "corrected" / "xgboost.joblib"
FEATURE_PATH = ROOT / "models" / "corrected" / "feature_columns.joblib"

VAL_PATH = ROOT / "data" / "features" / "validation_features.parquet"
TEST_PATH = ROOT / "data" / "features" / "test_features.parquet"

OUTPUT_DIR = ROOT / "reports" / "corrected"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CALIBRATOR_PATH = ROOT / "models" / "corrected" / "platt_calibrator.joblib"

ORIGINAL_THRESHOLD = 0.6455351710319519

# Load model and feature columns
model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

# Load validation and test data
val_df = pd.read_parquet(VAL_PATH)
test_df = pd.read_parquet(TEST_PATH)

X_val = val_df[feature_columns]
y_val = val_df["y"]

X_test = test_df[feature_columns]
y_test = test_df["y"]

# Generate raw probabilities
val_prob = model.predict_proba(X_val)[:, 1]
test_prob = model.predict_proba(X_test)[:, 1]

# Convert probabilities into logits for sigmoid calibration
EPSILON = 1e-6

def to_logit(probabilities):
    probabilities = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )
    return np.log(probabilities / (1 - probabilities)).reshape(-1, 1)

# Fit calibrator using validation data ONLY
calibrator = LogisticRegression()
calibrator.fit(to_logit(val_prob), y_val)

# Apply calibration to test probabilities
calibrated_test_prob = calibrator.predict_proba(
    to_logit(test_prob)
)[:, 1]

# Transform the original threshold through the same calibrator
calibrated_threshold = calibrator.predict_proba(
    to_logit(np.array([ORIGINAL_THRESHOLD]))
)[:, 1][0]

# Evaluate raw and calibrated probabilities on test data
raw_brier = brier_score_loss(y_test, test_prob)
calibrated_brier = brier_score_loss(
    y_test,
    calibrated_test_prob
)

raw_log_loss = log_loss(y_test, test_prob)
calibrated_log_loss = log_loss(
    y_test,
    calibrated_test_prob
)

raw_pr_auc = average_precision_score(y_test, test_prob)
calibrated_pr_auc = average_precision_score(
    y_test,
    calibrated_test_prob
)

raw_roc_auc = roc_auc_score(y_test, test_prob)
calibrated_roc_auc = roc_auc_score(
    y_test,
    calibrated_test_prob
)

print("\nCODEPULSE AI - PLATT CALIBRATION RESULTS")
print("----------------------------------------")

print(f"Raw Brier Score:        {raw_brier:.4f}")
print(f"Calibrated Brier Score: {calibrated_brier:.4f}")

print(f"\nRaw Log Loss:           {raw_log_loss:.4f}")
print(f"Calibrated Log Loss:    {calibrated_log_loss:.4f}")

print(f"\nRaw PR-AUC:             {raw_pr_auc:.4f}")
print(f"Calibrated PR-AUC:      {calibrated_pr_auc:.4f}")

print(f"\nRaw ROC-AUC:            {raw_roc_auc:.4f}")
print(f"Calibrated ROC-AUC:     {calibrated_roc_auc:.4f}")

print(f"\nOriginal threshold:     {ORIGINAL_THRESHOLD:.6f}")
print(f"Calibrated threshold:   {calibrated_threshold:.6f}")

# Save calibrator
joblib.dump(calibrator, CALIBRATOR_PATH)

# Save calibrated predictions
output = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "raw_probability": test_prob,
    "calibrated_probability": calibrated_test_prob,
})

output.to_csv(
    OUTPUT_DIR / "calibrated_test_predictions.csv",
    index=False
)

print(f"\nCalibrator saved to: {CALIBRATOR_PATH}")
print("Calibrated predictions saved successfully.")
