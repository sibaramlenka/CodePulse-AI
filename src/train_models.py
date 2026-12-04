
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

from xgboost import XGBClassifier


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "models" / "corrected"
REPORT_DIR = ROOT / "reports" / "corrected"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_parquet(DATA_DIR / "train_features.parquet")
val_df = pd.read_parquet(DATA_DIR / "validation_features.parquet")

TARGET = "y"

# Safety checks
assert "a_prior_rate" not in train_df.columns
assert "a_prior_rate" not in val_df.columns

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_val = val_df.drop(columns=[TARGET])
y_val = val_df[TARGET]

# Ensure feature columns match
assert list(X_train.columns) == list(X_val.columns)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Number of features:", len(X_train.columns))
print("Features:", list(X_train.columns))

print("\nTraining target distribution:")
print(y_train.value_counts())


# --------------------------------------------------
# 3. HANDLE CLASS IMBALANCE
# --------------------------------------------------

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nClass imbalance ratio:", round(scale_pos_weight, 2))


# --------------------------------------------------
# 4. DEFINE MODELS
# --------------------------------------------------

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=42
    )
}


# --------------------------------------------------
# 5. TRAIN AND EVALUATE
# --------------------------------------------------

results = []

for name, model in models.items():

    print("\n" + "=" * 55)
    print("TRAINING:", name)
    print("=" * 55)

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    # Default threshold
    predictions = (probabilities >= 0.5).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    pr_auc = average_precision_score(y_val, probabilities)
    roc_auc = roc_auc_score(y_val, probabilities)

    # Find best F1 threshold using validation data
    p_curve, r_curve, thresholds = precision_recall_curve(
        y_val, probabilities
    )

    f1_curve = (
        2 * p_curve[:-1] * r_curve[:-1]
        / (p_curve[:-1] + r_curve[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_curve)
    best_threshold = thresholds[best_index]

    best_predictions = (
        probabilities >= best_threshold
    ).astype(int)

    best_precision = precision_score(
        y_val, best_predictions, zero_division=0
    )

    best_recall = recall_score(
        y_val, best_predictions, zero_division=0
    )

    best_f1 = f1_score(
        y_val, best_predictions, zero_division=0
    )

    print("\nDefault threshold = 0.50")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("PR-AUC:", round(pr_auc, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    print("\nBest validation threshold:", round(best_threshold, 4))
    print("Best precision:", round(best_precision, 4))
    print("Best recall:", round(best_recall, 4))
    print("Best F1:", round(best_f1, 4))

    print("\nConfusion Matrix (threshold 0.50):")
    print(confusion_matrix(y_val, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_val, predictions, zero_division=0
    ))

    # Save corrected model separately
    model_filename = name.lower().replace(" ", "_") + ".joblib"
    model_path = MODEL_DIR / model_filename

    joblib.dump(model, model_path)

    results.append({
        "model": name,
        "precision_at_0.5": precision,
        "recall_at_0.5": recall,
        "f1_at_0.5": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "best_threshold": best_threshold,
        "best_precision": best_precision,
        "best_recall": best_recall,
        "best_validation_f1": best_f1
    })


# --------------------------------------------------
# 6. COMPARE MODELS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="pr_auc",
    ascending=False
)

print("\n" + "=" * 65)
print("CORRECTED MODEL COMPARISON")
print("=" * 65)

print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\nCorrected models saved in:", MODEL_DIR)
print("Comparison report saved in:", REPORT_DIR)


# --------------------------------------------------
# 7. SAVE FEATURE LIST
# --------------------------------------------------

joblib.dump(
    list(X_train.columns),
    MODEL_DIR / "feature_columns.joblib"
)

print("\nFeature list saved successfully!")
print("Corrected model training completed!")
