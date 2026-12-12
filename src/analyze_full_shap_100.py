
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/hybrid_early_stopping/hybrid_xgboost_early_stopping.joblib"
THRESHOLD_PATH = ROOT / "models/hybrid_early_stopping/best_threshold.npy"

X_TEST_PATH = ROOT / "data/hybrid/final/X_test.npy"
Y_TEST_PATH = ROOT / "data/hybrid/final/y_test.npy"

METADATA_PATH = ROOT / "data/hybrid/test_hybrid.parquet"

PREDICTIONS_PATH = ROOT / "reports/hybrid_early_stopping/test_predictions.csv"

OUTPUT_DIR = ROOT / "reports/hybrid_early_stopping"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLE_SIZE = 100

EMBEDDING_FEATURES = 768
NUMERICAL_FEATURES = 13
EXPECTED_FEATURES = EMBEDDING_FEATURES + NUMERICAL_FEATURES


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

print("\n========== CODEPULSE AI: FULL SHAP ERROR ANALYSIS ==========")

required_files = [
    MODEL_PATH,
    THRESHOLD_PATH,
    X_TEST_PATH,
    Y_TEST_PATH,
    METADATA_PATH,
    PREDICTIONS_PATH,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


# ============================================================
# LOAD ARTIFACTS
# ============================================================

print("\nLoading model and test artifacts...")

model = joblib.load(MODEL_PATH)

threshold = float(np.load(THRESHOLD_PATH))

X_test = np.load(X_TEST_PATH, mmap_mode="r")
y_test = np.load(Y_TEST_PATH)

metadata = pd.read_parquet(METADATA_PATH).reset_index(drop=True)
predictions = pd.read_csv(PREDICTIONS_PATH)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)
print("Metadata:", metadata.shape)
print("Predictions:", predictions.shape)
print("Validation-selected threshold:", threshold)


# ============================================================
# VALIDATE INPUT SHAPES
# ============================================================

if X_test.ndim != 2 or X_test.shape[1] != EXPECTED_FEATURES:
    raise ValueError(
        f"Expected X_test with {EXPECTED_FEATURES} features. "
        f"Received: {X_test.shape}"
    )

if y_test.ndim != 1:
    raise ValueError("y_test must be a one-dimensional array.")

if not (
    len(X_test) == len(y_test) == len(metadata) == len(predictions)
):
    raise ValueError("Test arrays, metadata and predictions are misaligned.")

if not np.isfinite(threshold) or not 0 <= threshold <= 1:
    raise ValueError("Invalid classification threshold.")


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_metadata = {"repo", "sha", "y"}

required_predictions = {
    "repo",
    "sha",
    "actual",
    "predicted",
    "risk_probability",
}

if not required_metadata.issubset(metadata.columns):
    raise ValueError("Required metadata columns are missing.")

if not required_predictions.issubset(predictions.columns):
    raise ValueError("Required prediction columns are missing.")


# ============================================================
# VALIDATE COMMIT IDENTITY AND ORDER
# ============================================================

metadata_identity = metadata[["repo", "sha"]].reset_index(drop=True)
prediction_identity = predictions[["repo", "sha"]].reset_index(drop=True)

if metadata_identity.isnull().any().any():
    raise ValueError("Metadata contains missing repository or SHA values.")

if prediction_identity.isnull().any().any():
    raise ValueError("Predictions contain missing repository or SHA values.")

if not metadata_identity.equals(prediction_identity):
    raise ValueError(
        "Commit identity or row order mismatch between metadata "
        "and predictions."
    )

if metadata_identity.duplicated().any():
    raise ValueError("Duplicate repository and SHA combinations found.")

print("\nCommit identity and order verified.")


# ============================================================
# VALIDATE LABELS AND PREDICTIONS
# ============================================================

actual = predictions["actual"].to_numpy()
predicted = predictions["predicted"].to_numpy()

if not np.array_equal(y_test, actual):
    raise ValueError("Prediction labels do not match y_test.")

if not np.array_equal(metadata["y"].to_numpy(), y_test):
    raise ValueError("Metadata labels do not match y_test.")

if not np.isin(actual, [0, 1]).all():
    raise ValueError("Actual labels must contain only 0 or 1.")

if not np.isin(predicted, [0, 1]).all():
    raise ValueError("Predicted labels must contain only 0 or 1.")

probabilities = pd.to_numeric(
    predictions["risk_probability"],
    errors="coerce",
).to_numpy(dtype=float)

if not np.isfinite(probabilities).all():
    raise ValueError("Risk probabilities contain invalid values.")

if not np.all((probabilities >= 0) & (probabilities <= 1)):
    raise ValueError("Risk probabilities must be between 0 and 1.")

expected_predictions = (probabilities >= threshold).astype(int)

if not np.array_equal(predicted, expected_predictions):
    raise ValueError(
        "Stored predictions do not match risk probabilities "
        "and the saved validation threshold."
    )

print("Label, probability and threshold validation passed.")


# ============================================================
# IDENTIFY FALSE POSITIVES AND FALSE NEGATIVES
# ============================================================

fp_indices = np.flatnonzero(
    (actual == 0) & (predicted == 1)
)

fn_indices = np.flatnonzero(
    (actual == 1) & (predicted == 0)
)

print("\nAvailable classification errors:")
print("False positives:", len(fp_indices))
print("False negatives:", len(fn_indices))

if len(fp_indices) < SAMPLE_SIZE:
    raise ValueError("Not enough false positives for sampling.")

if len(fn_indices) < SAMPLE_SIZE:
    raise ValueError("Not enough false negatives for sampling.")


# ============================================================
# SELECT REPRODUCIBLE SAMPLES
# ============================================================

rng = np.random.default_rng(RANDOM_STATE)

selected_fp = rng.choice(
    fp_indices,
    size=SAMPLE_SIZE,
    replace=False,
)

selected_fn = rng.choice(
    fn_indices,
    size=SAMPLE_SIZE,
    replace=False,
)

selected_indices = np.concatenate([selected_fp, selected_fn])

groups = np.array(
    ["FP"] * SAMPLE_SIZE + ["FN"] * SAMPLE_SIZE
)

X_sample = X_test[selected_indices]

selected_metadata = metadata.iloc[selected_indices].reset_index(drop=True)

selected_predictions = predictions.iloc[selected_indices].reset_index(drop=True)

print("\nSelected samples:")
print(pd.Series(groups).value_counts())


# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values for 200 commits...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    X_sample,
    check_additivity=False,
)

if isinstance(shap_values, list):
    shap_values = shap_values[-1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    if shap_values.shape[1] == X_sample.shape[1]:
        shap_values = shap_values[:, :, -1]
    elif shap_values.shape[2] == X_sample.shape[1]:
        shap_values = shap_values[:, -1, :]
    else:
        raise ValueError(f"Unexpected SHAP shape: {shap_values.shape}")

if shap_values.shape != X_sample.shape:
    raise ValueError(
        f"SHAP shape {shap_values.shape} "
        f"does not match sample shape {X_sample.shape}"
    )

if not np.isfinite(shap_values).all():
    raise ValueError("SHAP values contain NaN or infinite values.")

print("SHAP shape:", shap_values.shape)


# ============================================================
# SEPARATE EMBEDDING AND NUMERICAL CONTRIBUTIONS
# ============================================================

embedding_shap = shap_values[:, :EMBEDDING_FEATURES]
numerical_shap = shap_values[:, EMBEDDING_FEATURES:]

embedding_signed = embedding_shap.sum(axis=1)
numerical_signed = numerical_shap.sum(axis=1)

embedding_absolute = np.abs(embedding_shap).sum(axis=1)
numerical_absolute = np.abs(numerical_shap).sum(axis=1)

embedding_positive = embedding_signed > 0
numerical_positive = numerical_signed > 0


# ============================================================
# RECONSTRUCT MODEL MARGINS
# ============================================================

base_value = np.asarray(explainer.expected_value)

if base_value.size > 1:
    base_value = float(base_value.reshape(-1)[-1])
else:
    base_value = float(base_value.item())

model_margin = np.asarray(
    model.predict(
        X_sample,
        output_margin=True,
    )
).reshape(-1)

reconstructed_margin = base_value + shap_values.sum(axis=1)

margin_error = model_margin - reconstructed_margin

if len(model_margin) != len(X_sample):
    raise ValueError("Model margin output has an unexpected shape.")


# ============================================================
# BUILD COMMIT-LEVEL REPORT
# ============================================================

report = pd.DataFrame({
    "group": groups,
    "repo": selected_metadata["repo"].to_numpy(),
    "sha": selected_metadata["sha"].to_numpy(),
    "actual": selected_predictions["actual"].to_numpy(),
    "predicted": selected_predictions["predicted"].to_numpy(),
    "risk_probability": selected_predictions["risk_probability"].to_numpy(),
    "threshold": threshold,
    "embedding_signed_sum": embedding_signed,
    "numerical_signed_sum": numerical_signed,
    "embedding_absolute_sum": embedding_absolute,
    "numerical_absolute_sum": numerical_absolute,
    "embedding_pushes_risky": embedding_positive,
    "numerical_pushes_risky": numerical_positive,
    "model_margin": model_margin,
    "reconstructed_margin": reconstructed_margin,
    "margin_error": margin_error,
})

report_path = OUTPUT_DIR / "full_shap_100_commit_details.csv"

report.to_csv(report_path, index=False)


# ============================================================
# GROUP-LEVEL SUMMARY
# ============================================================

summary = report.groupby("group").agg(
    commit_count=("sha", "count"),
    mean_embedding_signed=("embedding_signed_sum", "mean"),
    median_embedding_signed=("embedding_signed_sum", "median"),
    mean_numerical_signed=("numerical_signed_sum", "mean"),
    median_numerical_signed=("numerical_signed_sum", "median"),
    mean_embedding_absolute=("embedding_absolute_sum", "mean"),
    mean_numerical_absolute=("numerical_absolute_sum", "mean"),
    embedding_pushes_risky_pct=("embedding_pushes_risky", "mean"),
    numerical_pushes_risky_pct=("numerical_pushes_risky", "mean"),
    mean_probability=("risk_probability", "mean"),
)

summary["embedding_pushes_risky_pct"] *= 100
summary["numerical_pushes_risky_pct"] *= 100

summary_path = OUTPUT_DIR / "full_shap_100_group_summary.csv"

summary.to_csv(summary_path)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n========== GROUP SUMMARY ==========")
print(summary.round(4).to_string())

print("\n========== SHAP MARGIN RECONSTRUCTION ==========")

print(
    "Maximum absolute margin reconstruction error:",
    float(np.abs(margin_error).max()),
)

print(
    "Mean absolute margin reconstruction error:",
    float(np.abs(margin_error).mean()),
)

print("\n========== REPORTS SAVED ==========")
print(report_path)
print(summary_path)

print("\nFull SHAP analysis completed successfully.")
