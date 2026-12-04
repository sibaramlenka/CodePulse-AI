
import pandas as pd
import json
from shap_explainer import explain_commit

def analyze_commit(commit_features):

    explanation = explain_commit(commit_features)

    risk = explanation["predicted_risk"]

    if risk >= 0.70:
        risk_level = "High"
    elif risk >= 0.40:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    result = {
        "project": "CodePulse AI",
        "predicted_risk": round(risk, 4),
        "risk_percentage": f"{risk:.2%}",
        "risk_level": risk_level,
        "top_contributions": explanation[
            "top_contributions"
        ]
    }

    return result


if __name__ == "__main__":

    df = pd.read_parquet(
        "data/features/validation_features.parquet"
    )

    from shap_explainer import feature_columns

    commit = df[feature_columns].sample(
        n=1,
        random_state=42
    )

    result = analyze_commit(commit)

    print("\nCODEPULSE AI – COMMIT ANALYSIS")
    print("=" * 40)
    print(json.dumps(result, indent=4))
