
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

test_meta = pd.read_parquet(
    ROOT / "data" / "processed" / "test.parquet"
)

predictions = pd.read_csv(
    ROOT / "reports" / "corrected" / "test_predictions.csv"
)

if len(test_meta) != len(predictions):
    raise ValueError("Dataset lengths do not match.")

if not (test_meta["y"].to_numpy() == predictions["actual"].to_numpy()).all():
    raise ValueError("Test rows are not aligned.")

df = pd.DataFrame({
    "repo": test_meta["repo"].to_numpy(),
    "actual": predictions["actual"],
    "predicted": predictions["predicted"],
    "risk_probability": predictions["risk_probability"],
})

report = (
    df.groupby("repo")
    .agg(
        commits=("actual", "size"),
        actual_positive_rate=("actual", "mean"),
        predicted_risky_rate=("predicted", "mean"),
        average_risk_probability=("risk_probability", "mean"),
        median_risk_probability=("risk_probability", "median"),
    )
    .reset_index()
)

for col in [
    "actual_positive_rate",
    "predicted_risky_rate",
    "average_risk_probability",
    "median_risk_probability",
]:
    report[col] = (report[col] * 100).round(2)

report = report.sort_values(
    "average_risk_probability",
    ascending=False
)

print("\nCODEPULSE AI - REPOSITORY RISK DISTRIBUTION\n")
print(report.to_string(index=False))

output_path = (
    ROOT / "reports" / "corrected" /
    "repository_risk_distribution.csv"
)

report.to_csv(output_path, index=False)
print(f"\nSaved to: {output_path}")
