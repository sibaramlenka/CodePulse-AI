
import joblib
import pandas as pd
import shap

# Load the trained numerical XGBoost model
model = joblib.load("models/corrected/xgboost.joblib")

# Load the original feature order
feature_columns = joblib.load(
    "models/corrected/feature_columns.joblib"
)

# Load validation data
df = pd.read_parquet(
    "data/features/validation_features.parquet"
)

# Select 100 samples for a quick test
X = df[feature_columns].sample(
    n=100,
    random_state=42
)

print("Model loaded successfully!")
print("Input shape:", X.shape)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer(X)

print("SHAP explanation generated!")
print("SHAP values shape:", shap_values.values.shape)
print("Base values shape:", shap_values.base_values.shape)
