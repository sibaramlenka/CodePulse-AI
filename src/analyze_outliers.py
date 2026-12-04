
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

train = pd.read_parquet(
    ROOT / "data" / "processed" / "train.parquet"
)

features = [
    "nfiles", "la", "ld", "hunks",
    "ndirs", "nexts", "test_ratio",
    "a_prior_n", "a_prior_rate",
    "a_days", "msg_len", "msg_ref"
]

# Calculate useful percentiles using training data only
summary = train[features].describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
).T

summary["skewness"] = train[features].skew()

print("\nFEATURE DISTRIBUTION ANALYSIS")
print(summary.round(3).to_string())

# Save report
report_path = ROOT / "reports" / "feature_distribution.csv"
summary.to_csv(report_path)

# Show extreme observations
print("\nTOP 10 LARGEST COMMITS BY LINES ADDED:")
print(
    train.nlargest(10, "la")[
        ["repo", "nfiles", "la", "ld", "hunks", "y"]
    ].to_string(index=False)
)

print("\nReport saved:", report_path)