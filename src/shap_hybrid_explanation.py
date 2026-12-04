
import os
import joblib
import numpy as np
import pandas as pd
import shap

# Load the trained hybrid model
model = joblib.load(
    "models/hybrid_early_stopping/hybrid_xgboost_early_stopping.joblib"
)

# Load numerical feature names
numerical_features = joblib.load(
    "models/corrected/feature_columns.joblib"
)

# Load hybrid validation features
X_val = np.load(
    "data/hybrid/final/X_validation.npy"
)

print("Validation data shape:", X_val.shape)

# Verify expected dimensions
assert X_val.shape[1] == 781
assert len(numerical_features) == 13

# Create names for all 781 features
embedding_features = [
    f"codebert_embedding_{i}"
    for i in range(768)
]

feature_names = embedding_features + numerical_features

# Select 100 validation samples
rng = np.random.default_rng(42)
indices = rng.choice(
    len(X_val),
    size=100,
    replace=False
)

X_sample = X_val[indices]

# Calculate SHAP values
print("\nGenerating hybrid SHAP explanations...")

explainer = shap.TreeExplainer(model)
raw_shap = explainer(X_sample)

shap_values = shap.Explanation(
    values=raw_shap.values,
    base_values=raw_shap.base_values,
    data=X_sample,
    feature_names=feature_names
)

# Calculate mean absolute SHAP importance
importance = np.abs(
    shap_values.values
).mean(axis=0)

ranking = pd.DataFrame({
    "Feature": feature_names,
    "Mean_SHAP_Importance": importance
})

ranking = ranking.sort_values(
    "Mean_SHAP_Importance",
    ascending=False
)

# Separate numerical and embedding importance
numerical_ranking = ranking[
    ranking["Feature"].isin(numerical_features)
]

embedding_ranking = ranking[
    ranking["Feature"].str.startswith(
        "codebert_embedding_"
    )
]

os.makedirs(
    "reports/hybrid_early_stopping",
    exist_ok=True
)

ranking.to_csv(
    "reports/hybrid_early_stopping/shap_all_features.csv",
    index=False
)

numerical_ranking.to_csv(
    "reports/hybrid_early_stopping/shap_numerical_features.csv",
    index=False
)

print("\nTOP 15 HYBRID FEATURES")
print(ranking.head(15).to_string(index=False))

print("\nTOP 10 NUMERICAL FEATURES")
print(numerical_ranking.head(10).to_string(index=False))

print("\nSHAP analysis completed successfully!")
