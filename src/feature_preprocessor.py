
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. LOAD TRAINED MODEL FEATURE CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    PROJECT_ROOT
    / "models"
    / "corrected"
    / "feature_columns.joblib"
)

FEATURE_COLUMNS = joblib.load(FEATURE_PATH)

# --------------------------------------------------
# 2. FEATURES THAT REQUIRE LOG1P TRANSFORMATION
# --------------------------------------------------

LOG_FEATURES = [
    "nfiles",
    "la",
    "ld",
    "hunks",
    "ndirs",
    "nexts",
    "a_prior_n",
    "a_days",
    "msg_len"
]

# --------------------------------------------------
# 3. PREPROCESS RAW COMMIT FEATURES
# --------------------------------------------------

def preprocess_commit_features(raw_features: dict) -> pd.DataFrame:

    """
    Validate and transform raw Git commit features
    into the exact format expected by XGBoost.
    """

    if not isinstance(raw_features, dict):
        raise TypeError("Input must be a dictionary")

    missing_features = (
        set(FEATURE_COLUMNS) - set(raw_features)
    )

    extra_features = (
        set(raw_features) - set(FEATURE_COLUMNS)
    )

    if missing_features:
        raise ValueError(
            f"Missing features: {sorted(missing_features)}"
        )

    if extra_features:
        raise ValueError(
            f"Unexpected features: {sorted(extra_features)}"
        )

    # Maintain the exact training feature order.
    X = pd.DataFrame(
        [raw_features],
        columns=FEATURE_COLUMNS
    )

    # Ensure every feature contains a valid number.
    try:
        X = X.astype(float)
    except (ValueError, TypeError) as error:
        raise ValueError(
            "All features must contain numeric values"
        ) from error

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Features cannot contain NaN or infinity"
        )

    # Validate features that require log1p.
    for feature in LOG_FEATURES:

        if (X[feature] < 0).any():
            raise ValueError(
                f"{feature} cannot contain negative values"
            )

    # Apply exactly the same transformation as training.
    X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES])

    return X