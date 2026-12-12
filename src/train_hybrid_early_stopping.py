
from pathlib import Path
import json
import joblib
import numpy as np
import mlflow

from src.mlops.tracking import configure_mlflow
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
# 2. Configure MLflow
# --------------------------------------------------

experiment = configure_mlflow()

print("MLflow experiment:", experiment.name)
print("MLflow experiment ID:", experiment.experiment_id)


# --------------------------------------------------
# 3. Load training and validation data
# --------------------------------------------------

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_validation.npy")
y_val = np.load(DATA_DIR / "y_validation.npy")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# --------------------------------------------------
# 4. Calculate class imbalance
# --------------------------------------------------

negative = np.sum(y_train == 0)
positive = np.sum(y_train == 1)

scale_pos_weight = negative / positive

print("Negative samples:", negative)
print("Positive samples:", positive)
print("Scale positive weight:", scale_pos_weight)


# --------------------------------------------------
# 5. Define XGBoost model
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
# 6. MLflow experiment run
# --------------------------------------------------

with mlflow.start_run(
    run_name="hybrid-xgboost-baseline"
):

    # ----------------------------------------------
    # 6.1 Log model parameters
    # ----------------------------------------------

    mlflow.log_params({
        "model_type": "XGBoost",
        "n_estimators": 1000,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": float(scale_pos_weight),
        "eval_metric": "aucpr",
        "early_stopping_rounds": 30,
        "tree_method": "hist",
        "random_state": 42,
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "input_features": X_train.shape[1]
    })

    # ----------------------------------------------
    # 6.2 Train model
    # ----------------------------------------------

    print("\nStarting hybrid model training...")

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50
    )

    print("\nTraining completed!")

    # ----------------------------------------------
    # 6.3 Best iteration
    # ----------------------------------------------

    best_iteration = model.best_iteration
    best_score = model.best_score

    print("Best iteration:", best_iteration)
    print("Best validation AUC-PR:", best_score)

    # ----------------------------------------------
    # 6.4 Validation predictions
    # ----------------------------------------------

    val_probs = model.predict_proba(X_val)[:, 1]

    pr_auc = average_precision_score(y_val, val_probs)
    roc_auc = roc_auc_score(y_val, val_probs)

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        val_probs
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]

    val_preds = (val_probs >= best_threshold).astype(int)

    # ----------------------------------------------
    # 6.5 Evaluation
    # ----------------------------------------------

    validation_precision = precision_score(y_val, val_preds)
    validation_recall = recall_score(y_val, val_preds)
    validation_f1 = f1_score(y_val, val_preds)
    validation_accuracy = accuracy_score(y_val, val_preds)

    print("\n========== VALIDATION RESULTS ==========")

    print("PR-AUC:", round(pr_auc, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Best threshold:", round(best_threshold, 6))
    print("Precision:", round(validation_precision, 4))
    print("Recall:", round(validation_recall, 4))
    print("F1-score:", round(validation_f1, 4))
    print("Accuracy:", round(validation_accuracy, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, val_preds))

    print("\nClassification Report:")
    print(classification_report(y_val, val_preds))

    # ----------------------------------------------
    # 6.6 Prepare validation metrics
    # ----------------------------------------------

    validation_metrics = {
        "best_iteration": float(best_iteration),
        "best_xgboost_validation_aucpr": float(best_score),
        "validation_pr_auc": float(pr_auc),
        "validation_roc_auc": float(roc_auc),
        "best_threshold": float(best_threshold),
        "validation_precision": float(validation_precision),
        "validation_recall": float(validation_recall),
        "validation_f1_score": float(validation_f1),
        "validation_accuracy": float(validation_accuracy)
    }

    # Log metrics to MLflow
    mlflow.log_metrics(validation_metrics)

    # ----------------------------------------------
    # 6.7 Save model and threshold
    # ----------------------------------------------

    model_path = MODEL_DIR / "hybrid_xgboost_early_stopping.joblib"
    threshold_path = MODEL_DIR / "best_threshold.npy"
    results_path = REPORT_DIR / "results.json"

    joblib.dump(model, model_path)

    np.save(
        threshold_path,
        best_threshold
    )

    # ----------------------------------------------
    # 6.8 Save training information
    # ----------------------------------------------

    results = {
        "best_iteration": int(best_iteration),
        "best_xgboost_validation_aucpr": float(best_score),
        "validation_pr_auc": float(pr_auc),
        "validation_roc_auc": float(roc_auc),
        "best_threshold": float(best_threshold),
        "precision": float(validation_precision),
        "recall": float(validation_recall),
        "f1_score": float(validation_f1),
        "accuracy": float(validation_accuracy)
    }

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    # ----------------------------------------------
    # 6.9 Log artifacts to MLflow
    # ----------------------------------------------

    mlflow.log_artifact(
        str(model_path),
        artifact_path="model"
    )

    mlflow.log_artifact(
        str(threshold_path),
        artifact_path="model"
    )

    mlflow.log_artifact(
        str(results_path),
        artifact_path="evaluation"
    )

    print("\nModel and results saved successfully!")
    print("MLflow run ID:", mlflow.active_run().info.run_id)

print("\nMLflow run completed successfully!")
