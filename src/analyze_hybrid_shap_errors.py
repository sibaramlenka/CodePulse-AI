
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models/hybrid_early_stopping/"
    "hybrid_xgboost_early_stopping.joblib"
)

X_TEST_PATH = ROOT / "data/hybrid/final/X_test.npy"
Y_TEST_PATH = ROOT / "data/hybrid/final/y_test.npy"

METADATA_PATH = ROOT / "data/hybrid/test_hybrid.parquet"

PREDICTIONS_PATH = (
    ROOT / "reports/hybrid_early_stopping/test_predictions.csv"
)

FEATURE_COLUMNS_PATH = (
    ROOT / "models/corrected/feature_columns.joblib"
)

OUTPUT_DIR = ROOT / "reports/hybrid_early_stopping"


# ============================================================
# 2. FEATURE CONFIGURATION
# ============================================================

EMBEDDING_DIMENSION = 768
EXPECTED_FEATURE_COUNT = 781

RANDOM_SEED = 42
SAMPLES_PER_GROUP = 10

NUMERIC_COLUMNS = joblib.load(FEATURE_COLUMNS_PATH)

if len(NUMERIC_COLUMNS) != 13:
    raise ValueError(
        f"Expected 13 numerical features, got {len(NUMERIC_COLUMNS)}."
    )

if len(set(NUMERIC_COLUMNS)) != len(NUMERIC_COLUMNS):
    raise ValueError("Duplicate numerical feature names detected.")

FEATURE_NAMES = (
    [f"codebert_embedding_{i}" for i in range(EMBEDDING_DIMENSION)]
    + NUMERIC_COLUMNS
)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


def verify(condition, message):
    if not condition:
        raise ValueError(f"FAILED: {message}")

    print(f"PASSED: {message}")


# ============================================================
# 4. LOAD DATA
# ============================================================

print("\n========== HYBRID SHAP ERROR ANALYSIS ==========")

for path in [
    MODEL_PATH,
    X_TEST_PATH,
    Y_TEST_PATH,
    METADATA_PATH,
    PREDICTIONS_PATH,
    FEATURE_COLUMNS_PATH,
]:
    require_file(path)

print("\nLoading model and test data...")

model = joblib.load(MODEL_PATH)

X_test = np.load(X_TEST_PATH, mmap_mode="r")
y_test = np.load(Y_TEST_PATH)

metadata = pd.read_parquet(METADATA_PATH)
predictions = pd.read_csv(PREDICTIONS_PATH)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)
print("Metadata:", metadata.shape)
print("Predictions:", predictions.shape)


# ============================================================
# 5. VALIDATE DATA STRUCTURE
# ============================================================

verify(
    X_test.ndim == 2 and X_test.shape[1] == EXPECTED_FEATURE_COUNT,
    "Hybrid feature matrix has 781 features.",
)

verify(
    y_test.ndim == 1,
    "Test labels are one-dimensional.",
)

verify(
    len(X_test) == len(y_test) == len(metadata) == len(predictions),
    "All test datasets have matching row counts.",
)

required_metadata_columns = [
    "repo",
    "sha",
    "subj",
    "y",
] + NUMERIC_COLUMNS

required_prediction_columns = [
    "repo",
    "sha",
    "actual",
    "predicted",
    "risk_probability",
]

missing_metadata = (
    set(required_metadata_columns) - set(metadata.columns)
)

missing_predictions = (
    set(required_prediction_columns) - set(predictions.columns)
)

if missing_metadata:
    raise ValueError(
        f"Missing metadata columns: {missing_metadata}"
    )

if missing_predictions:
    raise ValueError(
        f"Missing prediction columns: {missing_predictions}"
    )


# ============================================================
# 6. VERIFY COMMIT IDENTITY AND LABEL ALIGNMENT
# ============================================================

print("\n========== ALIGNMENT VALIDATION ==========")

metadata_identity = (
    metadata[["repo", "sha"]].reset_index(drop=True)
)

prediction_identity = (
    predictions[["repo", "sha"]].reset_index(drop=True)
)

verify(
    metadata_identity.equals(prediction_identity),
    "Prediction repository and SHA ordering matches metadata.",
)

verify(
    not metadata_identity.isnull().any().any(),
    "Commit identities contain no missing values.",
)

verify(
    not metadata_identity.duplicated().any(),
    "Commit identities are unique.",
)

verify(
    np.array_equal(metadata["y"].to_numpy(), y_test),
    "Metadata labels match y_test.",
)

verify(
    np.array_equal(predictions["actual"].to_numpy(), y_test),
    "Prediction labels match y_test.",
)

verify(
    np.isin(y_test, [0, 1]).all(),
    "Labels contain only binary values.",
)

actual = predictions["actual"].to_numpy()
predicted = predictions["predicted"].to_numpy()

verify(
    np.isin(predicted, [0, 1]).all(),
    "Predictions contain only binary values.",
)

probabilities = predictions["risk_probability"].to_numpy(
    dtype=np.float64
)

verify(
    np.isfinite(probabilities).all(),
    "Risk probabilities contain no NaN or infinite values.",
)

verify(
    ((probabilities >= 0) & (probabilities <= 1)).all(),
    "Risk probabilities are between zero and one.",
)


# ============================================================
# 7. VERIFY NUMERICAL FEATURE ALIGNMENT
# ============================================================

print("\n========== FEATURE ALIGNMENT ==========")

metadata_features = metadata[
    NUMERIC_COLUMNS
].to_numpy(dtype=np.float64)

matrix_features = np.asarray(
    X_test[:, EMBEDDING_DIMENSION:],
    dtype=np.float64,
)

verify(
    np.allclose(
        metadata_features,
        matrix_features,
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    ),
    "Numerical features match the hybrid matrix.",
)

verify(
    len(FEATURE_NAMES) == EXPECTED_FEATURE_COUNT,
    "Feature names match the hybrid feature dimension.",
)


# ============================================================
# 8. IDENTIFY PREDICTION GROUPS
# ============================================================

print("\n========== PREDICTION GROUPS ==========")

groups = np.full(len(predictions), "TN", dtype=object)

groups[(actual == 1) & (predicted == 1)] = "TP"
groups[(actual == 0) & (predicted == 1)] = "FP"
groups[(actual == 1) & (predicted == 0)] = "FN"

print(pd.Series(groups).value_counts().to_string())


# ============================================================
# 9. SELECT BALANCED SAMPLES
# ============================================================

print("\n========== SAMPLE SELECTION ==========")

rng = np.random.default_rng(RANDOM_SEED)

selected_indices = []

for group in ["TP", "TN", "FP", "FN"]:

    group_indices = np.flatnonzero(groups == group)

    sample_size = min(
        SAMPLES_PER_GROUP,
        len(group_indices)
    )

    chosen = rng.choice(
        group_indices,
        size=sample_size,
        replace=False,
    )

    selected_indices.extend(chosen.tolist())

selected_indices = np.asarray(
    selected_indices,
    dtype=np.int64,
)

if len(selected_indices) == 0:
    raise ValueError("No test samples were selected.")

X_sample = np.asarray(
    X_test[selected_indices],
    dtype=np.float32,
)

print("Selected samples:", len(selected_indices))


# ============================================================
# 10. GENERATE SHAP VALUES
# ============================================================

print("\n========== SHAP CALCULATION ==========")

explainer = shap.TreeExplainer(model)

shap_output = explainer.shap_values(X_sample)

shap_values = np.asarray(shap_output)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

if shap_values.shape != X_sample.shape:
    raise ValueError(
        f"Unexpected SHAP shape: {shap_values.shape}; "
        f"expected {X_sample.shape}."
    )

if not np.isfinite(shap_values).all():
    raise ValueError("SHAP values contain NaN or infinite values.")

print("SHAP shape:", shap_values.shape)


# ============================================================
# 11. CREATE COMMIT-LEVEL EXPLANATIONS
# ============================================================

print("\n========== CREATING EXPLANATIONS ==========")

summary_rows = []
feature_rows = []

for row_number, original_index in enumerate(selected_indices):

    values = shap_values[row_number]

    embedding_values = values[:EMBEDDING_DIMENSION]
    numerical_values = values[EMBEDDING_DIMENSION:]

    meta = metadata.iloc[original_index]
    prediction = predictions.iloc[original_index]

    summary_rows.append({
        "repo": meta["repo"],
        "sha": meta["sha"],
        "subject": meta["subj"],
        "group": groups[original_index],

        "actual": int(prediction["actual"]),
        "predicted": int(prediction["predicted"]),
        "risk_probability": float(
            prediction["risk_probability"]
        ),

        "embedding_absolute_contribution": float(
            np.abs(embedding_values).sum()
        ),

        "embedding_positive_contribution": float(
            np.maximum(embedding_values, 0).sum()
        ),

        "embedding_negative_contribution": float(
            np.minimum(embedding_values, 0).sum()
        ),

        "numerical_absolute_contribution": float(
            np.abs(numerical_values).sum()
        ),

        "numerical_positive_contribution": float(
            np.maximum(numerical_values, 0).sum()
        ),

        "numerical_negative_contribution": float(
            np.minimum(numerical_values, 0).sum()
        ),
    })

    for feature_index, feature in enumerate(NUMERIC_COLUMNS):

        shap_value = float(
            numerical_values[feature_index]
        )

        if shap_value > 0:
            impact = "Increases model risk score"
        elif shap_value < 0:
            impact = "Decreases model risk score"
        else:
            impact = "No contribution"

        feature_value = float(
            X_test[
                original_index,
                EMBEDDING_DIMENSION + feature_index,
            ]
        )

        feature_rows.append({
            "repo": meta["repo"],
            "sha": meta["sha"],
            "group": groups[original_index],

            "feature": feature,
            "feature_value": feature_value,
            "shap_value": shap_value,
            "impact": impact,
        })


# ============================================================
# 12. SAVE ANALYSIS RESULTS
# ============================================================

print("\n========== SAVING RESULTS ==========")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

summary = pd.DataFrame(summary_rows)
feature_details = pd.DataFrame(feature_rows)

summary_path = (
    OUTPUT_DIR / "test_shap_commit_summary.csv"
)

details_path = (
    OUTPUT_DIR / "test_shap_numerical_details.csv"
)

summary.to_csv(summary_path, index=False)
feature_details.to_csv(details_path, index=False)

print("Saved:", summary_path)
print("Saved:", details_path)


# ============================================================
# 13. DISPLAY GROUP SUMMARY
# ============================================================

print("\n========== SHAP GROUP SUMMARY ==========")

group_summary = summary.groupby("group")[
    [
        "embedding_absolute_contribution",
        "numerical_absolute_contribution",
    ]
].mean()

print(group_summary.round(4).to_string())


# ============================================================
# 14. TOP NUMERICAL CONTRIBUTORS
# ============================================================

print("\n========== TOP NUMERICAL CONTRIBUTORS ==========")

feature_details["absolute_shap"] = (
    feature_details["shap_value"].abs()
)

top_features = (
    feature_details
    .groupby(["group", "feature"])["absolute_shap"]
    .mean()
    .sort_values(ascending=False)
)

print(top_features.round(4).to_string())


# ============================================================
# 15. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("HYBRID SHAP ERROR ANALYSIS COMPLETED SUCCESSFULLY.")
print("=" * 65)
