
import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Load model and feature names
model = joblib.load("models/corrected/xgboost.joblib")
feature_columns = joblib.load(
    "models/corrected/feature_columns.joblib"
)

# Load validation data
df = pd.read_parquet(
    "data/features/validation_features.parquet"
)

# Select 1000 validation commits
X = df[feature_columns].sample(
    n=1000,
    random_state=42
)

# Generate SHAP explanations
explainer = shap.TreeExplainer(model)
shap_values = explainer(X)

# Create output directory
os.makedirs("reports/corrected", exist_ok=True)

# 1. SHAP Beeswarm Plot
shap.plots.beeswarm(
    shap_values,
    max_display=13,
    show=False
)
plt.tight_layout()
plt.savefig(
    "reports/corrected/shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 2. Global Feature Importance
shap.plots.bar(
    shap_values,
    max_display=13,
    show=False
)
plt.tight_layout()
plt.savefig(
    "reports/corrected/shap_global_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("SHAP visualizations generated successfully!")
print("1. reports/corrected/shap_beeswarm.png")
print("2. reports/corrected/shap_global_importance.png")
