
import joblib
import pandas as pd
import shap

# Load model and feature names
model = joblib.load("models/corrected/xgboost.joblib")
feature_columns = joblib.load(
    "models/corrected/feature_columns.joblib"
)

# Load validation data
df = pd.read_parquet(
    "data/features/validation_features.parquet"
)

X = df[feature_columns].sample(
    n=1000,
    random_state=42
)

# Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X)

# Calculate mean absolute SHAP value
importance = pd.DataFrame({
    "Feature": feature_columns,
    "Mean_SHAP_Importance": abs(
        shap_values.values
    ).mean(axis=0)
})

importance = importance.sort_values(
    "Mean_SHAP_Importance",
    ascending=False
)

print("\nSHAP FEATURE IMPORTANCE")
print(importance.to_string(index=False))

importance.to_csv(
    "reports/corrected/shap_feature_ranking.csv",
    index=False
)

print("\nSaved SHAP feature ranking!")
