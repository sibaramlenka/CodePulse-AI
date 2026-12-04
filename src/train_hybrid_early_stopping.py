
from pathlib import Path
import json
import joblib
import numpy as np

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "hybrid" / "final"
MODEL_DIR = ROOT / "models" / "hybrid_early_stopping"
REPORT_DIR = ROOT / "reports" / "hybrid_early_stopping"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load training and validation data
# --------------------------------------------------

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_validation.npy")
y_val = np.load(DATA_DIR / "y_validation.npy")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# --------------------------------------------------
# 3. Calculate class imbalance weight
# --------------------------------------------------

negative = np.sum(y_train == 0)
positive = np.sum(y_train == 1)

scale_pos_weight = negative / positive

print("Negative samples:", negative)
print("Positive samples:", positive)
print("Scale positive weight:", scale_pos_weight)

# --------------------------------------------------
# 4. Configure XGBoost with early stopping
# --------------------------------------------------

model = XGBClassifier(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    early_stopping_rounds=30,
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

# --------------------------------------------------
# 5. Train model
# --------------------------------------------------

print("\nStarting hybrid model training...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=50
)

print("\nTraining completed!")

# --------------------------------------------------
# 6. Best iteration
# --------------------------------------------------

best_iteration = model.best_iteration
best_score = model.best_score

print("Best iteration:", best_iteration)
print("Best validation AUC-PR:", best_score)

# --------------------------------------------------
# 7. Validation predictions
# --------------------------------------------------

val_probs = model.predict_proba(X_val)[:, 1]

pr_auc = average_precision_score(y_val, val_probs)
roc_auc = roc_auc_score(y_val, val_probs)

precision, recall, thresholds = precision_recall_curve(
    y_val, val_probs
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

val_preds = (val_probs >= best_threshold).astype(int)

# --------------------------------------------------
# 8. Evaluation
# --------------------------------------------------

print("\n========== VALIDATION RESULTS ==========")

print("PR-AUC:", round(pr_auc, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("Best threshold:", round(best_threshold, 6))
print("Precision:", round(precision_score(y_val, val_preds), 4))
print("Recall:", round(recall_score(y_val, val_preds), 4))
print("F1-score:", round(f1_score(y_val, val_preds), 4))
print("Accuracy:", round(accuracy_score(y_val, val_preds), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, val_preds))

print("\nClassification Report:")
print(classification_report(y_val, val_preds))

# --------------------------------------------------
# 9. Save model and threshold
# --------------------------------------------------

joblib.dump(
    model,
    MODEL_DIR / "hybrid_xgboost_early_stopping.joblib"
)

np.save(
    MODEL_DIR / "best_threshold.npy",
    best_threshold
)

# Save training information
results = {
    "best_iteration": int(best_iteration),
    "best_xgboost_validation_aucpr": float(best_score),
    "validation_pr_auc": float(pr_auc),
    "validation_roc_auc": float(roc_auc),
    "best_threshold": float(best_threshold),
    "precision": float(precision_score(y_val, val_preds)),
    "recall": float(recall_score(y_val, val_preds)),
    "f1_score": float(f1_score(y_val, val_preds)),
    "accuracy": float(accuracy_score(y_val, val_preds))
}

with open(REPORT_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nModel and results saved successfully!")
