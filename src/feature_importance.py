
import pandas as pd
import joblib

from pathlib import Path
from sklearn.inspection import permutation_importance

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "models" / "corrected"
REPORT_DIR = ROOT / "reports" / "corrected"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD VALIDATION DATA
# --------------------------------------------------

df = pd.read_parquet(
    DATA_DIR / "validation_features.parquet"
)

X = df.drop(columns=["y"])
y = df["y"]

assert "a_prior_rate" not in X.columns

print("Validation shape:", X.shape)
print("Number of features:", len(X.columns))


# --------------------------------------------------
# 3. LOAD CORRECTED MODELS
# --------------------------------------------------

model_files = {
    "XGBoost": MODEL_DIR / "xgboost.joblib",
    "Random Forest": MODEL_DIR / "random_forest.joblib"
}

all_results = []


# --------------------------------------------------
# 4. PERMUTATION IMPORTANCE
# --------------------------------------------------

for name, model_path in model_files.items():

    print("\n" + "=" * 55)
    print("ANALYSING:", name)
    print("=" * 55)

    model = joblib.load(model_path)

    result = permutation_importance(
        model,
        X,
        y,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    })

    importance_df = importance_df.sort_values(
        "importance_mean",
        ascending=False
    )

    importance_df["model"] = name

    print("\nFeature importance:")
    print(importance_df.round(5).to_string(index=False))

    all_results.append(importance_df)


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

final_results = pd.concat(
    all_results,
    ignore_index=True
)

output_path = REPORT_DIR / "permutation_feature_importance.csv"

final_results.to_csv(
    output_path,
    index=False
)

print("\nFeature importance analysis completed!")
print("Saved:", output_path)
