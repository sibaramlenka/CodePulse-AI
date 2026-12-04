
import numpy as np
import joblib
from pathlib import Path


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

FEATURE_COLUMNS_PATH = (
    PROJECT_ROOT
    / "models"
    / "corrected"
    / "feature_columns.joblib"
)


# --------------------------------------------------
# 2. LOAD MODEL AND FEATURE INFORMATION
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

numerical_features = joblib.load(
    FEATURE_COLUMNS_PATH
)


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
# 4. SHAP EXPLAINER
# --------------------------------------------------

# Initialized only when an explanation is requested.
explainer = None


# --------------------------------------------------
# 5. COMMON INPUT VALIDATION
# --------------------------------------------------

def prepare_hybrid_features(commit_features):

    X = np.asarray(
        commit_features,
        dtype=np.float32
    )

    # Convert 1D input into a single-row matrix.
    if X.shape == (781,):
        X = X.reshape(1, -1)

    # Validate feature dimensions.
    if X.shape != (1, 781):
        raise ValueError(
            "Expected exactly one commit with 781 features."
        )

    # Reject NaN and infinite values.
    if not np.isfinite(X).all():
        raise ValueError(
            "Input contains missing or infinite values."
        )

    return X


# --------------------------------------------------
# 6. PREDICTION-ONLY FUNCTION
# --------------------------------------------------

def predict_hybrid_commit(commit_features):

    X = prepare_hybrid_features(commit_features)

    # Predict probability of class 1 (bug-inducing commit).
    probability = float(
        model.predict_proba(X)[0][1]
    )

    return probability


# --------------------------------------------------
# 7. SHAP EXPLANATION FUNCTION
# --------------------------------------------------

def explain_hybrid_commit(commit_features):

    global explainer

    X = prepare_hybrid_features(commit_features)

    # Import and initialize SHAP only when needed.
    if explainer is None:
        import shap
        explainer = shap.TreeExplainer(model)

    # Calculate predicted risk.
    probability = float(
        model.predict_proba(X)[0][1]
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
