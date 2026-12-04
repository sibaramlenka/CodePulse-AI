
import numpy as np
import pandas as pd
import shap
import joblib

# Load model
model = joblib.load(
    "models/hybrid_early_stopping/hybrid_xgboost_early_stopping.joblib"
)

# Load numerical feature names
numerical_features = joblib.load(
    "models/corrected/feature_columns.joblib"
)

# Load validation data
X_val = np.load(
    "data/hybrid/final/X_validation.npy"
)

# Select one commit
X = X_val[[42]]

# Predict probability
probability = float(model.predict_proba(X)[0][1])

# Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)[0]

# Split contributions
embedding_values = shap_values[:768]
numerical_values = shap_values[768:]

# Human-readable feature names
feature_names = {
    "la": "Lines added",
    "ld": "Lines deleted",
    "nfiles": "Files changed",
    "hunks": "Changed code sections",
    "test_ratio": "Test-file ratio",
    "a_days": "Author activity history",
    "a_prior_n": "Author previous commits",
    "ndirs": "Directories changed",
    "nexts": "File-extension diversity",
    "msg_len": "Commit message length",
    "msg_ref": "Issue reference",
    "commit_hour": "Commit hour",
    "commit_day": "Commit weekday"
}

# Create numerical explanation
results = []

for feature, value in zip(
    numerical_features,
    numerical_values
):
    results.append({
        "feature": feature_names.get(feature, feature),
        "shap": float(value)
    })

results.sort(
    key=lambda item: abs(item["shap"]),
    reverse=True
)

print("\nCODEPULSE HYBRID EXPLANATION")
print("=" * 40)

print(f"Predicted bug risk: {probability:.2%}")

print("\nTOP FACTORS INCREASING RISK:")

for item in [
    x for x in results if x["shap"] > 0
][:3]:
    print(f"- {item['feature']}")

print("\nTOP FACTORS DECREASING RISK:")

for item in [
    x for x in results if x["shap"] < 0
][:3]:
    print(f"- {item['feature']}")

# Summarize embedding contribution
embedding_positive = float(
    np.maximum(embedding_values, 0).sum()
)

embedding_negative = float(
    np.minimum(embedding_values, 0).sum()
)

print("\nCODEBERT CONTRIBUTION:")
print(f"Positive contribution: {embedding_positive:.4f}")
print(f"Negative contribution: {embedding_negative:.4f}")

print(
    "\nCodeBERT learned representations contributed "
    "to this prediction. Individual embedding dimensions "
    "are not directly human-interpretable."
)

print("\nExplanation generated successfully!")
