
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = ROOT / "reports" / "model_comparison"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Previously recorded experiment results
data = [
    {
        "model": "Numerical XGBoost",
        "test_pr_auc": 0.4048,
        "test_roc_auc": 0.8046,
        "test_precision": 0.3104,
        "test_recall": 0.6577,
        "test_f1": 0.4217,
        "test_brier_raw": 0.2098,
        "test_brier_calibrated": 0.0958
    },
    {
        "model": "CodeBERT",
        "test_pr_auc": 0.2971,
        "test_roc_auc": 0.7349,
        "test_precision": 0.2679,
        "test_recall": 0.5694,
        "test_f1": 0.3643,
        "test_brier_raw": 0.1164,
        "test_brier_calibrated": None
    },
    {
        "model": "Hybrid XGBoost",
        "test_pr_auc": 0.4025,
        "test_roc_auc": 0.8093,
        "test_precision": 0.3288,
        "test_recall": 0.6377,
        "test_f1": 0.4339,
        "test_brier_raw": 0.1957,
        "test_brier_calibrated": None
    }
]

df = pd.DataFrame(data)

# Save complete comparison
output_file = REPORT_DIR / "final_model_comparison.csv"
df.to_csv(output_file, index=False)

print("\n========== FINAL MODEL COMPARISON ==========")
print(df.round(4).to_string(index=False))

print("\nBest model by metric:")

for metric in [
    "test_pr_auc",
    "test_roc_auc",
    "test_precision",
    "test_recall",
    "test_f1"
]:
    best = df.loc[df[metric].idxmax()]

    print(
        f"{metric}: {best['model']} "
        f"({best[metric]:.4f})"
    )

print("\nComparison saved:", output_file)
