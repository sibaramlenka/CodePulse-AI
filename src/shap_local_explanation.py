
import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("models/corrected/xgboost.joblib")

# Load feature names
feature_columns = joblib.load(
    "models/corrected/feature_columns.joblib"
)

# Load validation data
df = pd.read_parquet(
    "data/features/validation_features.parquet"
)

# Select one commit
X = df[feature_columns].sample(
    n=1,
    random_state=42
)

# Predict bug risk
probability = model.predict_proba(X)[0][1]

print("\nCODEPULSE COMMIT RISK EXPLANATION")
print("--------------------------------")
print(f"Predicted bug risk: {probability:.2%}")

# Generate SHAP explanation
explainer = shap.TreeExplainer(model)
shap_values = explainer(X)

# Extract contributions
values = shap_values.values[0]

contributions = pd.DataFrame({
    "Feature": feature_columns,
    "Feature_Value": X.iloc[0].values,
    "SHAP_Value": values
})

contributions["Impact"] = contributions[
    "SHAP_Value"
].apply(
    lambda x: "Increases risk" if x > 0
    else "Decreases risk"
)

contributions["Absolute_Impact"] = (
    contributions["SHAP_Value"].abs()
)

contributions = contributions.sort_values(
    "Absolute_Impact",
    ascending=False
)

print("\nFEATURE CONTRIBUTIONS")
print(contributions[
    ["Feature", "Feature_Value", "SHAP_Value", "Impact"]
].to_string(index=False))

# Save waterfall visualization
os.makedirs("reports/corrected", exist_ok=True)

shap.plots.waterfall(
    shap_values[0],
    max_display=13,
    show=False
)

plt.tight_layout()
plt.savefig(
    "reports/corrected/shap_local_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nLocal explanation saved successfully!")
