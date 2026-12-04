
import joblib
import pandas as pd
import shap

MODEL_PATH = "models/corrected/xgboost.joblib"
FEATURE_PATH = "models/corrected/feature_columns.joblib"

# Load model and explainer once
model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

explainer = shap.TreeExplainer(model)

FEATURE_NAMES = {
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


def explain_commit(commit_features):

    # Validate input
    if not isinstance(commit_features, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if len(commit_features) != 1:
        raise ValueError("Provide exactly one commit")

    missing = set(feature_columns) - set(commit_features.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    # Maintain the model's expected feature order
    X = commit_features[feature_columns]

    # Predict risk
    probability = float(model.predict_proba(X)[0][1])

    # Generate SHAP explanation
    shap_values = explainer(X)

    contributions = []

    for feature, value, shap_value in zip(
        feature_columns,
        X.iloc[0].values,
        shap_values.values[0]
    ):
        contributions.append({
            "feature": FEATURE_NAMES.get(feature, feature),
            "value": float(value),
            "shap_value": float(shap_value),
            "impact": (
                "Increases risk"
                if shap_value > 0
                else "Decreases risk"
            )
        })

    contributions.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    return {
        "predicted_risk": probability,
        "top_contributions": contributions[:6]
    }
