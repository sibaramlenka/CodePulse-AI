
import numpy as np
import pandas as pd
import shap
import joblib

# Load numerical model
numerical_model = joblib.load(
    "models/corrected/xgboost.joblib"
)

# Load hybrid model
hybrid_model = joblib.load(
    "models/hybrid_early_stopping/hybrid_xgboost_early_stopping.joblib"
)

# Feature names
feature_columns = joblib.load(
    "models/corrected/feature_columns.joblib"
)

# Load numerical validation data
df = pd.read_parquet(
    "data/features/validation_features.parquet"
)

# Load hybrid validation data
X_hybrid = np.load(
    "data/hybrid/final/X_validation.npy"
)

# Use identical validation row indices
rng = np.random.default_rng(42)
indices = rng.choice(len(df), 100, replace=False)

X_num = df.iloc[indices][feature_columns]
X_hyb = X_hybrid[indices]

# Calculate SHAP values
num_explainer = shap.TreeExplainer(numerical_model)
hyb_explainer = shap.TreeExplainer(hybrid_model)

num_values = num_explainer.shap_values(X_num)
hyb_values = hyb_explainer.shap_values(X_hyb)

# Extract numerical-feature SHAP values
hyb_num_values = hyb_values[:, 768:]

# Calculate average absolute SHAP importance
num_importance = np.abs(num_values).mean(axis=0)
hyb_importance = np.abs(hyb_num_values).mean(axis=0)

comparison = pd.DataFrame({
    "Feature": feature_columns,
    "Numerical_Importance": num_importance,
    "Hybrid_Importance": hyb_importance
})

# Compare within-model normalized numerical importance
comparison["Numerical_Share"] = (
    comparison["Numerical_Importance"]
    / comparison["Numerical_Importance"].sum() * 100
)

comparison["Hybrid_Numerical_Share"] = (
    comparison["Hybrid_Importance"]
    / comparison["Hybrid_Importance"].sum() * 100
)

comparison = comparison.sort_values(
    "Numerical_Share",
    ascending=False
)

print("\nFAIR SHAP COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "reports/hybrid_early_stopping/fair_shap_comparison.csv",
    index=False
)

print("\nFair comparison saved successfully!")
