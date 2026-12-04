
import pandas as pd

from shap_explainer import explain_commit

df = pd.read_parquet(
    "data/features/validation_features.parquet"
)

feature_columns = [
    "la", "ld", "nfiles", "hunks", "test_ratio",
    "a_days", "a_prior_n", "ndirs", "nexts",
    "msg_len", "msg_ref", "commit_hour", "commit_day"
]

commit = df[feature_columns].sample(
    n=1,
    random_state=42
)

result = explain_commit(commit)

print("\nREUSABLE CODEPULSE EXPLANATION")
print("Predicted risk:", f"{result['predicted_risk']:.2%}")

for item in result["top_contributions"]:
    print(
        item["feature"],
        "->",
        item["impact"],
        "| SHAP:",
        round(item["shap_value"], 4)
    )
