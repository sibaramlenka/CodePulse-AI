
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load validation dataset only
df = pd.read_parquet(
    DATA_DIR / "validation_features.parquet"
)

X = df.drop(columns=["y"])
y = df["y"]

models = {
    "XGBoost": MODEL_DIR / "xgboost.joblib",
    "Random Forest": MODEL_DIR / "random_forest.joblib"
}

thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90
]

results = []

for model_name, model_path in models.items():

    print(f"\nAnalysing {model_name}...")

    model = joblib.load(model_path)

    # Get probability of positive class
    probabilities = model.predict_proba(X)[:, 1]

    for threshold in thresholds:

        # Convert probabilities into predictions
        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y, predictions, zero_division=0
        )

        recall = recall_score(
            y, predictions, zero_division=0
        )

        f1 = f1_score(
            y, predictions, zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        false_positive_rate = (
            fp / (fp + tn)
            if (fp + tn) > 0 else 0
        )

        results.append({
            "model": model_name,
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": false_positive_rate,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn
        })

# Save results
results_df = pd.DataFrame(results)

output_path = REPORT_DIR / "threshold_analysis.csv"

results_df.to_csv(output_path, index=False)

# Display best F1 threshold for each model
print("\nBEST F1 THRESHOLDS")

for model_name in models:

    model_results = results_df[
        results_df["model"] == model_name
    ]

    best_row = model_results.loc[
        model_results["f1"].idxmax()
    ]

    print(f"\n{model_name}")
    print(best_row.to_string())

print("\nThreshold analysis completed!")
print(f"Results saved to: {output_path}")
