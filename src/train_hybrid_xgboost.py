
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "hybrid" / "final"
MODEL_DIR = ROOT / "models" / "hybrid"
REPORT_DIR = ROOT / "reports" / "hybrid"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------
# 1. LOAD DATA
# --------------------------------------

print("Loading hybrid datasets...")

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_validation.npy")
y_val = np.load(DATA_DIR / "y_validation.npy")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

assert X_train.shape[1] == 781
assert X_val.shape[1] == 781

# Calculate class imbalance weight
negative = np.sum(y_train == 0)
positive = np.sum(y_train == 1)

scale_pos_weight = negative / positive

print("Positive samples:", positive)
print("Negative samples:", negative)
print("Scale positive weight:", scale_pos_weight)


# --------------------------------------
# 2. INITIALIZE XGBOOST
# --------------------------------------

print("\nInitializing Hybrid XGBoost...")

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)


# --------------------------------------
# 3. TRAIN MODEL
# --------------------------------------

print("\nTraining started...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=50
)

print("\nTraining completed!")


# --------------------------------------
# 4. VALIDATION PREDICTIONS
# --------------------------------------

print("\nEvaluating on validation data...")

probabilities = model.predict_proba(X_val)[:, 1]

pr_auc = average_precision_score(
    y_val, probabilities
)

roc_auc = roc_auc_score(
    y_val, probabilities
)

precision, recall, thresholds = precision_recall_curve(
    y_val, probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

predictions = (
    probabilities >= best_threshold
).astype(int)

precision_value = precision_score(
    y_val, predictions, zero_division=0
)

recall_value = recall_score(
    y_val, predictions, zero_division=0
)

f1_value = f1_score(
    y_val, predictions, zero_division=0
)


# --------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------

print("\n========== HYBRID VALIDATION RESULTS ==========")

print(f"PR-AUC:    {pr_auc:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"Precision: {precision_value:.4f}")
print(f"Recall:    {recall_value:.4f}")
print(f"F1 Score:  {f1_value:.4f}")
print(f"Threshold: {best_threshold:.6f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    zero_division=0
))


# --------------------------------------
# 6. SAVE MODEL AND RESULTS
# --------------------------------------

joblib.dump(
    model,
    MODEL_DIR / "hybrid_xgboost.joblib"
)

np.save(
    MODEL_DIR / "hybrid_threshold.npy",
    best_threshold
)

results = pd.DataFrame([{
    "model": "Hybrid XGBoost",
    "features": 781,
    "PR_AUC": pr_auc,
    "ROC_AUC": roc_auc,
    "precision": precision_value,
    "recall": recall_value,
    "F1": f1_value,
    "threshold": best_threshold
}])

results.to_csv(
    REPORT_DIR / "hybrid_validation_results.csv",
    index=False
)

print("\nModel saved successfully!")
print("Model path:", MODEL_DIR)
print("Results saved:", REPORT_DIR)

print("\nHybrid XGBoost training completed!")
