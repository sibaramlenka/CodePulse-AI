
import numpy as np
import joblib
from pathlib import Path

from src.feature_schema import FEATURE_COLUMNS, EXPECTED_HYBRID_FEATURES


# --------------------------------------------------
# 1. PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "hybrid_early_stopping"
    / "hybrid_xgboost_early_stopping.joblib"
)

# Feature order is maintained in source code.
numerical_features = FEATURE_COLUMNS


# --------------------------------------------------
# 2. LAZY MODEL LOADING
# --------------------------------------------------

model = None
explainer = None


def get_model():

    global model

    if model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained hybrid model not found: {MODEL_PATH}"
            )

        model = joblib.load(MODEL_PATH)

    return model


# --------------------------------------------------
# 3. FEATURE DISPLAY NAMES
# --------------------------------------------------

FEATURE_NAMES = {
    "la": "Lines added",
    "ld": "Lines deleted",
    "nfiles": "Files changed",
    "hunks": "Changed code sections",
    "test_ratio": "Test-file ratio",
    "a_days": "Author activity history",
    "a_prior_n": "Author previous commits",
    "ndirs": "Directories changed",
    "nexts": "File-extension diversity",
    "msg_len": "Commit message length",
    "msg_ref": "Issue reference",
    "commit_hour": "Commit hour",
    "commit_day": "Commit weekday"
}


# --------------------------------------------------
# 4. COMMON INPUT VALIDATION
# --------------------------------------------------

def prepare_hybrid_features(commit_features):

    X = np.asarray(
        commit_features,
        dtype=np.float32
    )

    # Convert 1D input into a single-row matrix.
    if X.shape == (EXPECTED_HYBRID_FEATURES,):
        X = X.reshape(1, -1)

    # Validate feature dimensions.
    if X.shape != (1, EXPECTED_HYBRID_FEATURES):
        raise ValueError(
            f"Expected exactly one commit with "
            f"{EXPECTED_HYBRID_FEATURES} features."
        )

    # Reject NaN and infinite values.
    if not np.isfinite(X).all():
        raise ValueError(
            "Input contains missing or infinite values."
        )

    return X


# --------------------------------------------------
# 5. PREDICTION-ONLY FUNCTION
# --------------------------------------------------

def predict_hybrid_commit(commit_features):

    X = prepare_hybrid_features(commit_features)

    trained_model = get_model()

    # Predict probability of class 1 (bug-inducing commit).
    probability = float(
        trained_model.predict_proba(X)[0][1]
    )

    return probability


# --------------------------------------------------
# 6. SHAP EXPLANATION FUNCTION
# --------------------------------------------------

def explain_hybrid_commit(commit_features):

    global explainer

    X = prepare_hybrid_features(commit_features)

    trained_model = get_model()

    # Initialize SHAP only when an explanation is requested.
    if explainer is None:
        import shap
        explainer = shap.TreeExplainer(trained_model)

    # Calculate predicted risk.
    probability = float(
        trained_model.predict_proba(X)[0][1]
    )

    # Calculate SHAP values.
    values = explainer.shap_values(X)[0]

    # Separate numerical and CodeBERT contributions.
    numerical_values = values[768:]
    embedding_values = values[:768]

    numerical_results = []

    for feature, value in zip(
        numerical_features,
        numerical_values
    ):

        numerical_results.append({

            "feature": feature,

            "name": FEATURE_NAMES.get(
                feature,
                feature
            ),

            "shap_value": float(value),

            "impact": (
                "Increases risk"
                if value > 0
                else "Decreases risk"
            )
        })

    # Sort numerical features by absolute SHAP impact.
    numerical_results.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    return {

        "predicted_risk": probability,

        "numerical_explanations": numerical_results,

        "codebert_positive_contribution": float(
            np.maximum(embedding_values, 0).sum()
        ),

        "codebert_negative_contribution": float(
            np.minimum(embedding_values, 0).sum()
        )
    }
