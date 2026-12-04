
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "hybrid" / "final"
MODEL_DIR = ROOT / "models" / "hybrid_early_stopping"
REPORT_DIR = ROOT / "reports" / "hybrid_early_stopping"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load model and frozen threshold
# --------------------------------------------------

model = joblib.load(
    MODEL_DIR / "hybrid_xgboost_early_stopping.joblib"
)

threshold = float(
    np.load(MODEL_DIR / "best_threshold.npy")
)

print("Loaded model successfully!")
print("Frozen threshold:", threshold)
print("Best iteration:", model.best_iteration)

# --------------------------------------------------
# 3. Load test dataset
# --------------------------------------------------

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("\nTest shape:", X_test.shape)
print("Test samples:", len(y_test))
print("Positive samples:", np.sum(y_test == 1))
print("Negative samples:", np.sum(y_test == 0))

# --------------------------------------------------
# 4. Generate predictions
# --------------------------------------------------

print("\nGenerating test predictions...")

test_probs = model.predict_proba(X_test)[:, 1]

test_preds = (test_probs >= threshold).astype(int)

# --------------------------------------------------
# 5. Calculate evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, test_preds)
precision = precision_score(y_test, test_preds)
recall = recall_score(y_test, test_preds)
f1 = f1_score(y_test, test_preds)

pr_auc = average_precision_score(y_test, test_probs)
roc_auc = roc_auc_score(y_test, test_probs)
brier = brier_score_loss(y_test, test_probs)

cm = confusion_matrix(y_test, test_preds)

print("\n========== HYBRID TEST RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("PR-AUC:", round(pr_auc, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("Brier Score:", round(brier, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, test_preds))

# --------------------------------------------------
# 6. Save predictions
# --------------------------------------------------

predictions = pd.DataFrame({
    "actual": y_test,
    "predicted": test_preds,
    "risk_probability": test_probs,
    "threshold": threshold
})

predictions.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

# --------------------------------------------------
# 7. Save evaluation metrics
# --------------------------------------------------

results = {
    "best_iteration": int(model.best_iteration),
    "threshold": threshold,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "pr_auc": float(pr_auc),
    "roc_auc": float(roc_auc),
    "brier_score": float(brier),
    "confusion_matrix": cm.tolist()
}

with open(REPORT_DIR / "test_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nTest predictions and metrics saved successfully!")