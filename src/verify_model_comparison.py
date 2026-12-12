
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = ROOT / "data" / "hybrid" / "test_hybrid.parquet"

FILES = {
    "Numerical XGBoost": {
        "path": ROOT / "reports" / "corrected" / "test_predictions.csv",
        "probability_column": "risk_probability",
    },
    "CodeBERT": {
        "path": ROOT / "reports" / "codebert" / "test_predictions.csv",
        "probability_column": "probability",
    },
    "Hybrid XGBoost": {
        "path": (
            ROOT
            / "reports"
            / "hybrid_early_stopping"
            / "test_predictions.csv"
        ),
        "probability_column": "risk_probability",
    },
}


# ============================================================
# LOAD REFERENCE TEST METADATA
# ============================================================

print("\n========== MODEL COMPARISON VERIFICATION ==========")

if not METADATA_PATH.exists():
    raise FileNotFoundError(f"Test metadata not found: {METADATA_PATH}")

metadata = pd.read_parquet(METADATA_PATH).reset_index(drop=True)

required_metadata = {"repo", "sha", "y"}
missing_metadata = required_metadata - set(metadata.columns)

if missing_metadata:
    raise ValueError(f"Missing metadata columns: {missing_metadata}")

expected_labels = metadata["y"].to_numpy()

if not np.isin(expected_labels, [0, 1]).all():
    raise ValueError("Reference test labels must contain only 0 and 1.")

if metadata[["repo", "sha"]].isnull().any().any():
    raise ValueError("Reference metadata contains missing commit identities.")

if metadata.duplicated(subset=["repo", "sha"]).any():
    raise ValueError("Duplicate commit identities found in reference metadata.")

print("Expected test rows:", len(metadata))
print("Expected positive labels:", int(expected_labels.sum()))
print("Expected negative labels:", int((expected_labels == 0).sum()))


# ============================================================
# VERIFY EACH MODEL
# ============================================================

verified_models = []

for model_name, config in FILES.items():

    path = config["path"]
    probability_column = config["probability_column"]

    print("\n" + "=" * 75)
    print(model_name)
    print("=" * 75)

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file for {model_name} not found: {path}"
        )

    predictions = pd.read_csv(path)

    required_columns = {
        "actual",
        "predicted",
        probability_column,
    }

    missing_columns = required_columns - set(predictions.columns)

    if missing_columns:
        raise ValueError(
            f"{model_name}: Missing columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # Row count validation
    # --------------------------------------------------------

    if len(predictions) != len(metadata):
        raise ValueError(
            f"{model_name}: Row count mismatch. "
            f"Expected {len(metadata)}, received {len(predictions)}."
        )

    actual = predictions["actual"].to_numpy()
    predicted = predictions["predicted"].to_numpy()

    probability = predictions[probability_column].to_numpy(dtype=float)

    # --------------------------------------------------------
    # Label and prediction validation
    # --------------------------------------------------------

    if not np.isin(actual, [0, 1]).all():
        raise ValueError(f"{model_name}: Actual labels must be 0 or 1.")

    if not np.isin(predicted, [0, 1]).all():
        raise ValueError(f"{model_name}: Predicted labels must be 0 or 1.")

    labels_match = np.array_equal(actual, expected_labels)

    if not labels_match:
        raise ValueError(
            f"{model_name}: Test-label order does not match reference metadata."
        )

    # --------------------------------------------------------
    # Probability validation
    # --------------------------------------------------------

    if not np.isfinite(probability).all():
        raise ValueError(
            f"{model_name}: Probabilities contain NaN or infinity."
        )

    if not np.all((probability >= 0) & (probability <= 1)):
        raise ValueError(
            f"{model_name}: Probabilities must be between 0 and 1."
        )

    # --------------------------------------------------------
    # Commit identity validation when available
    # --------------------------------------------------------

    identity_verified = False

    if {"repo", "sha"}.issubset(predictions.columns):

        reference_identity = metadata[
            ["repo", "sha"]
        ].reset_index(drop=True)

        prediction_identity = predictions[
            ["repo", "sha"]
        ].reset_index(drop=True)

        if prediction_identity.isnull().any().any():
            raise ValueError(
                f"{model_name}: Missing repository or SHA values."
            )

        if not reference_identity.equals(prediction_identity):
            raise ValueError(
                f"{model_name}: Commit identity or row order mismatch."
            )

        identity_verified = True

    # --------------------------------------------------------
    # Threshold consistency
    # --------------------------------------------------------

    threshold_verified = False

    if "threshold" in predictions.columns:

        thresholds = predictions["threshold"].to_numpy(dtype=float)

        if not np.isfinite(thresholds).all():
            raise ValueError(
                f"{model_name}: Threshold contains NaN or infinity."
            )

        if not np.all((thresholds >= 0) & (thresholds <= 1)):
            raise ValueError(
                f"{model_name}: Threshold must be between 0 and 1."
            )

        if not np.allclose(thresholds, thresholds[0]):
            raise ValueError(
                f"{model_name}: Multiple decision thresholds found."
            )

        expected_predictions = (
            probability >= thresholds[0]
        ).astype(int)

        threshold_verified = np.array_equal(
            predicted,
            expected_predictions,
        )

        if not threshold_verified:
            raise ValueError(
                f"{model_name}: Stored predictions do not match "
                "the stored decision threshold."
            )

    # --------------------------------------------------------
    # Reproduce evaluation metrics
    # --------------------------------------------------------

    metrics = {
        "PR-AUC": average_precision_score(actual, probability),
        "ROC-AUC": roc_auc_score(actual, probability),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1": f1_score(
            actual, predicted, zero_division=0
        ),
    }

    print("Rows:", len(predictions))
    print("Positive labels:", int(actual.sum()))
    print("Labels match reference metadata: YES")
    print(
        "Probability range:",
        f"{probability.min():.6f} - {probability.max():.6f}",
    )

    if identity_verified:
        print("Commit identity and order: VERIFIED")
    else:
        print(
            "Commit identity: NOT INDEPENDENTLY VERIFIED "
            "(repo/sha columns unavailable)"
        )

    if "threshold" in predictions.columns:
        print("Threshold consistency: VERIFIED")
    else:
        print("Threshold consistency: NOT CHECKED (no threshold column)")

    print("\nReproduced metrics:")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.6f}")

    verified_models.append({
        "model": model_name,
        **metrics,
    })


# ============================================================
# FINAL COMPARISON
# ============================================================

comparison = pd.DataFrame(verified_models).set_index("model")

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

print(comparison.round(6).to_string())

print("\nAll three models passed the available comparison checks.")
print("Verification completed successfully.")
