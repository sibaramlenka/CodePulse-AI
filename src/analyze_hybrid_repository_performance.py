
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "data" / "hybrid" / "test_hybrid.parquet"

PREDICTIONS_FILE = (
    ROOT / "reports" / "hybrid_early_stopping" / "test_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports" / "hybrid_early_stopping"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load repository metadata and predictions
# --------------------------------------------------

metadata = pd.read_parquet(DATA_FILE)
predictions = pd.read_csv(PREDICTIONS_FILE)

required_metadata = {"repo", "sha", "y"}
required_predictions = {
    "actual", "predicted", "risk_probability"
}

if not required_metadata.issubset(metadata.columns):
    raise ValueError(
        f"Missing metadata columns: {required_metadata - set(metadata.columns)}"
    )

if not required_predictions.issubset(predictions.columns):
    raise ValueError(
        f"Missing prediction columns: "
        f"{required_predictions - set(predictions.columns)}"
    )

if len(metadata) != len(predictions):
    raise ValueError("Metadata and prediction row counts do not match.")

# Verify that predictions correspond to the correct commits.
if not np.array_equal(
    metadata["y"].to_numpy(),
    predictions["actual"].to_numpy()
):
    raise ValueError(
        "Label order mismatch. Do not calculate repository metrics."
    )

df = pd.DataFrame({
    "repo": metadata["repo"].to_numpy(),
    "sha": metadata["sha"].to_numpy(),
    "actual": predictions["actual"].to_numpy(),
    "predicted": predictions["predicted"].to_numpy(),
    "risk_probability": predictions["risk_probability"].to_numpy()
})

print("Alignment verification passed!")
print("Total commits:", len(df))
print("Repositories:", df["repo"].nunique())

# --------------------------------------------------
# 3. Calculate repository-wise metrics
# --------------------------------------------------

results = []

for repo, group in df.groupby("repo"):

    y_true = group["actual"].to_numpy()
    y_pred = group["predicted"].to_numpy()
    y_prob = group["risk_probability"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    results.append({
        "repository": repo,
        "commits": len(group),
        "actual_positives": int(np.sum(y_true == 1)),
        "predicted_risky": int(np.sum(y_pred == 1)),
        "actual_bug_rate": float(np.mean(y_true)),
        "predicted_risky_rate": float(np.mean(y_pred)),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "pr_auc": average_precision_score(y_true, y_prob),
        "roc_auc": (
            roc_auc_score(y_true, y_prob)
            if len(np.unique(y_true)) == 2
            else np.nan
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn)
    })

report = pd.DataFrame(results)

report = report.sort_values(
    "f1_score", ascending=False
).reset_index(drop=True)

# --------------------------------------------------
# 4. Display results
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

print("\n========== REPOSITORY-WISE RESULTS ==========")
print(report.round(4).to_string(index=False))

# --------------------------------------------------
# 5. Save report
# --------------------------------------------------

output_file = OUTPUT_DIR / "repository_performance.csv"

report.to_csv(output_file, index=False)

print("\nSaved report:", output_file)

# --------------------------------------------------
# 6. Best and weakest repositories
# --------------------------------------------------

print("\nBest F1 repository:")
print(report.iloc[0][["repository", "f1_score"]])

print("\nWeakest F1 repository:")
print(report.iloc[-1][["repository", "f1_score"]])

print("\nHighest false-positive repository:")
print(
    report.loc[
        report["false_positives"].idxmax(),
        ["repository", "false_positives"]
    ]
)

print("\nHighest recall repository:")
print(
    report.loc[
        report["recall"].idxmax(),
        ["repository", "recall"]
    ]
)
