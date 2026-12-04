
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parent.parent

predictions = pd.read_csv(
    ROOT / "reports" / "corrected" / "test_predictions.csv"
)

y_true = predictions["actual"]
y_prob = predictions["risk_probability"]

# Baseline: predict the test-set positive rate for every commit
baseline_probability = y_true.mean()
baseline_brier = brier_score_loss(
    y_true,
    np.full(len(y_true), baseline_probability)
)

model_brier = brier_score_loss(y_true, y_prob)
brier_skill = 1 - (model_brier / baseline_brier)

print("\nBRIER SCORE COMPARISON")
print(f"Model Brier Score:    {model_brier:.4f}")
print(f"Baseline Brier Score: {baseline_brier:.4f}")
print(f"Brier Skill Score:    {brier_skill:.4f}")

# Divide predictions into 10 approximately equal-sized groups
df = pd.DataFrame({
    "actual": y_true,
    "probability": y_prob,
})

df["probability_bin"] = pd.qcut(
    df["probability"],
    q=10,
    duplicates="drop"
)

calibration = (
    df.groupby("probability_bin", observed=True)
    .agg(
        commits=("actual", "size"),
        mean_predicted_probability=("probability", "mean"),
        actual_positive_rate=("actual", "mean"),
    )
    .reset_index()
)

calibration["mean_predicted_probability"] *= 100
calibration["actual_positive_rate"] *= 100

calibration["mean_predicted_probability"] = (
    calibration["mean_predicted_probability"].round(2)
)
calibration["actual_positive_rate"] = (
    calibration["actual_positive_rate"].round(2)
)

print("\nPROBABILITY BIN ANALYSIS")
print(calibration.to_string(index=False))

output_path = (
    ROOT / "reports" / "corrected" /
    "probability_bin_analysis.csv"
)

calibration.to_csv(output_path, index=False)

print(f"\nSaved to: {output_path}")
