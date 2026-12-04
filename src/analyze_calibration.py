
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parent.parent

test_meta = pd.read_parquet(
    ROOT / "data" / "processed" / "test.parquet"
)

predictions = pd.read_csv(
    ROOT / "reports" / "corrected" / "test_predictions.csv"
)

if len(test_meta) != len(predictions):
    raise ValueError("Dataset lengths do not match.")

if not np.array_equal(
    test_meta["y"].to_numpy(),
    predictions["actual"].to_numpy()
):
    raise ValueError("Test rows are not aligned.")

df = pd.DataFrame({
    "repo": test_meta["repo"].to_numpy(),
    "actual": predictions["actual"],
    "probability": predictions["risk_probability"],
})

# Overall calibration
overall_brier = brier_score_loss(
    df["actual"],
    df["probability"]
)

print("\nOVERALL BRIER SCORE")
print(f"{overall_brier:.4f}")

# Repository-level calibration
results = []

for repo, group in df.groupby("repo"):
    results.append({
        "repo": repo,
        "commits": len(group),
        "actual_rate": group["actual"].mean(),
        "mean_predicted_probability": group["probability"].mean(),
        "brier_score": brier_score_loss(
            group["actual"],
            group["probability"]
        ),
    })

report = pd.DataFrame(results)

for col in ["actual_rate", "mean_predicted_probability"]:
    report[col] = (report[col] * 100).round(2)

report["brier_score"] = report["brier_score"].round(4)

report = report.sort_values("brier_score")

print("\nREPOSITORY-WISE CALIBRATION")
print(report.to_string(index=False))

output_path = (
    ROOT / "reports" / "corrected" /
    "calibration_analysis.csv"
)

report.to_csv(output_path, index=False)

print(f"\nSaved to: {output_path}")
