
import os
import json
import joblib
import pandas as pd
import shap

model = joblib.load("models/corrected/xgboost.joblib")

feature_columns = joblib.load(
    "models/corrected/feature_columns.joblib"
)

df = pd.read_parquet(
    "data/features/validation_features.parquet"
)

X = df[feature_columns].sample(
    n=1,
    random_state=42
)

probability = float(model.predict_proba(X)[0][1])

explainer = shap.TreeExplainer(model)
shap_values = explainer(X)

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

contributions = []

for feature, value, shap_value in zip(
    feature_columns,
    X.iloc[0].values,
    shap_values.values[0]
):
    contributions.append({
        "feature": feature_names.get(feature, feature),
        "feature_value": float(value),
        "shap_value": float(shap_value),
        "impact": (
            "Increases risk"
            if shap_value > 0
            else "Decreases risk"
        )
    })

contributions.sort(
    key=lambda x: abs(x["shap_value"]),
    reverse=True
)

result = {
    "model": "Numerical XGBoost",
    "predicted_risk": probability,
    "top_contributions": contributions[:6]
}

os.makedirs("reports/corrected", exist_ok=True)

with open(
    "reports/corrected/commit_explanation.json",
    "w"
) as file:
    json.dump(result, file, indent=4)

print(json.dumps(result, indent=4))
print("\nExplanation saved successfully!")
