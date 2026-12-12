
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/hybrid_early_stopping/"
    "test_shap_numerical_details.csv"
)

OUTPUT = (
    ROOT / "reports/hybrid_early_stopping/"
    "shap_direction_analysis.csv"
)

GROUPS = ["TP", "TN", "FP", "FN"]


# ============================================================
# 2. LOAD INPUT
# ============================================================

print("\n========== SHAP DIRECTION ANALYSIS ==========")

if not INPUT.exists():
    raise FileNotFoundError(
        f"SHAP input file not found: {INPUT}"
    )

df = pd.read_csv(INPUT)

required_columns = ["group", "feature", "shap_value"]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

if df.empty:
    raise ValueError("SHAP input file is empty.")

df["shap_value"] = pd.to_numeric(
    df["shap_value"],
    errors="coerce",
)

if not np.isfinite(df["shap_value"]).all():
    raise ValueError(
        "SHAP values contain missing or infinite values."
    )

if not df["group"].isin(GROUPS).all():
    raise ValueError(
        "Unexpected prediction group found."
    )

print("Input rows:", len(df))
print("Unique features:", df["feature"].nunique())
print("Prediction groups:", sorted(df["group"].unique()))


# ============================================================
# 3. CALCULATE SHAP DIRECTION STATISTICS
# ============================================================

results = (
    df.groupby(["group", "feature"])
    .agg(
        mean_signed_shap=("shap_value", "mean"),

        mean_absolute_shap=(
            "shap_value",
            lambda x: x.abs().mean()
        ),

        positive_count=(
            "shap_value",
            lambda x: (x > 0).sum()
        ),

        negative_count=(
            "shap_value",
            lambda x: (x < 0).sum()
        ),

        zero_count=(
            "shap_value",
            lambda x: (x == 0).sum()
        ),

        sample_count=("shap_value", "count"),
    )
    .reset_index()
)


# ============================================================
# 4. IDENTIFY DOMINANT DIRECTION
# ============================================================

def get_direction(value):

    if value > 0:
        return "Increases risk score"

    if value < 0:
        return "Decreases risk score"

    return "Neutral"


results["dominant_direction"] = (
    results["mean_signed_shap"]
    .apply(get_direction)
)


# ============================================================
# 5. CALCULATE DIRECTION COUNTS
# ============================================================

results["positive_percentage"] = (
    results["positive_count"]
    / results["sample_count"]
    * 100
)

results["negative_percentage"] = (
    results["negative_count"]
    / results["sample_count"]
    * 100
)


# ============================================================
# 6. SORT RESULTS
# ============================================================

results = results.sort_values(
    ["group", "mean_absolute_shap"],
    ascending=[True, False],
).reset_index(drop=True)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

results.to_csv(
    OUTPUT,
    index=False,
)

print("\nSaved:", OUTPUT)


# ============================================================
# 8. DISPLAY GROUP-WISE RESULTS
# ============================================================

for group in GROUPS:

    group_results = results[
        results["group"] == group
    ]

    print("\n" + "=" * 65)
    print(f"GROUP: {group}")
    print("=" * 65)

    if group_results.empty:
        print("No samples available.")
        continue

    print(
        group_results.head(8)
        .round(4)
        .to_string(index=False)
    )


# ============================================================
# 9. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("SHAP DIRECTION ANALYSIS COMPLETED SUCCESSFULLY.")
print("=" * 65)
