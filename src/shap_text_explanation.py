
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

probability = model.predict_proba(X)[0][1]

explainer = shap.TreeExplainer(model)
shap_values = explainer(X)

contributions = pd.DataFrame({
    "feature": feature_columns,
    "shap": shap_values.values[0]
})

positive = contributions[
    contributions["shap"] > 0
].sort_values("shap", ascending=False)

negative = contributions[
    contributions["shap"] < 0
].sort_values("shap")

feature_names = {
    "la": "lines added",
    "ld": "lines deleted",
    "nfiles": "number of changed files",
    "hunks": "changed code sections",
    "test_ratio": "test-file ratio",
    "a_days": "author activity history",
    "a_prior_n": "author's previous commit count",
    "ndirs": "directories changed",
    "nexts": "file-extension diversity",
    "msg_len": "commit message length",
    "msg_ref": "issue reference in message",
    "commit_hour": "commit hour",
    "commit_day": "commit weekday"
}

print("\nCODEPULSE AI EXPLANATION")
print("========================")

print(f"Predicted bug risk: {probability:.2%}")

print("\nTop factors increasing risk:")
for _, row in positive.head(3).iterrows():
    print(f"- {feature_names[row['feature']]}")

print("\nTop factors decreasing risk:")
for _, row in negative.head(3).iterrows():
    print(f"- {feature_names[row['feature']]}")

print("\nExplanation generated successfully!")
