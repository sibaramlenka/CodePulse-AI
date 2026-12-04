
import numpy as np
import pandas as pd
import shap
import joblib

# Load hybrid model
model = joblib.load(
    "models/hybrid_early_stopping/hybrid_xgboost_early_stopping.joblib"
)

# Load feature names
numerical_features = joblib.load(
    "models/corrected/feature_columns.joblib"
)

embedding_features = [
    f"codebert_embedding_{i}" for i in range(768)
]

feature_names = embedding_features + numerical_features

# Load validation data
X_val = np.load(
    "data/hybrid/final/X_validation.npy"
)

# Select one commit
X = X_val[[42]]

# Predict risk
probability = model.predict_proba(X)[0][1]

# Generate SHAP explanation
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Split numerical and embedding contributions
values = shap_values[0]

numerical_values = values[768:]
embedding_values = values[:768]

# Numerical explanation
numerical_results = pd.DataFrame({
    "Feature": numerical_features,
    "SHAP_Value": numerical_values
})

numerical_results["Impact"] = np.where(
    numerical_results["SHAP_Value"] > 0,
    "Increases risk",
    "Decreases risk"
)

numerical_results["Absolute_Impact"] = (
    numerical_results["SHAP_Value"].abs()
)

numerical_results = numerical_results.sort_values(
    "Absolute_Impact",
    ascending=False
)

# CodeBERT explanation
embedding_results = pd.DataFrame({
    "Feature": embedding_features,
    "SHAP_Value": embedding_values
})

embedding_results["Absolute_Impact"] = (
    embedding_results["SHAP_Value"].abs()
)

embedding_results = embedding_results.sort_values(
    "Absolute_Impact",
    ascending=False
)

print("\nHYBRID CODEPULSE PREDICTION")
print("=" * 40)
print(f"Predicted risk: {probability:.2%}")

print("\nTOP NUMERICAL CONTRIBUTIONS")
print(
    numerical_results.head(8)[
        ["Feature", "SHAP_Value", "Impact"]
    ].to_string(index=False)
)

print("\nTOP 5 CODEBERT DIMENSIONS")
print(
    embedding_results.head(5)[
        ["Feature", "SHAP_Value"]
    ].to_string(index=False)
)

print("\nHybrid local explanation completed!")
