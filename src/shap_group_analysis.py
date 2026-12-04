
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

# Load validation data
X_val = np.load("data/hybrid/final/X_validation.npy")

# Select 100 validation samples
rng = np.random.default_rng(42)
indices = rng.choice(len(X_val), 100, replace=False)
X_sample = X_val[indices]

# Generate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# Split SHAP values into two groups
numerical_shap = shap_values[:, 768:]
embedding_shap = shap_values[:, :768]

# Calculate absolute contribution per commit
numerical_contribution = np.abs(
    numerical_shap
).sum(axis=1)

embedding_contribution = np.abs(
    embedding_shap
).sum(axis=1)

# Calculate average group contribution
results = pd.DataFrame({
    "Feature_Group": [
        "Numerical features",
        "CodeBERT embeddings"
    ],
    "Average_Absolute_Contribution": [
        numerical_contribution.mean(),
        embedding_contribution.mean()
    ]
})

print("\nSHAP GROUP CONTRIBUTION")
print(results.to_string(index=False))

# Calculate relative share of total absolute contribution
total = results[
    "Average_Absolute_Contribution"
].sum()

results["Relative_Share"] = (
    results["Average_Absolute_Contribution"] / total * 100
)

print("\nRELATIVE CONTRIBUTION SHARE")
print(results.to_string(index=False))

results.to_csv(
    "reports/hybrid_early_stopping/shap_group_analysis.csv",
    index=False
)

print("\nGroup analysis completed!")
