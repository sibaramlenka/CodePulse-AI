
from pathlib import Path
import sys
import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.feature_preprocessor import preprocess_commit_features

# --------------------------------------------------
# 1. LOAD THE TRAINED XGBOOST MODEL
# --------------------------------------------------


MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "corrected"
    / "xgboost.joblib"
)

model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# 2. SAMPLE RAW COMMIT FEATURES
# --------------------------------------------------

raw_features = {
    "nfiles": 4,
    "la": 100,
    "ld": 25,
    "hunks": 5,
    "ndirs": 2,
    "nexts": 3,
    "test_ratio": 0.5,
    "a_prior_n": 10,
    "a_days": 30,
    "msg_len": 50,
    "msg_ref": 1,
    "commit_hour": 14,
    "commit_day": 2
}

# --------------------------------------------------
# 3. PREPROCESS FEATURES
# --------------------------------------------------

processed_features = preprocess_commit_features(
    raw_features
)

# --------------------------------------------------
# 4. GENERATE MODEL PREDICTION
# --------------------------------------------------

probabilities = model.predict_proba(
    processed_features
)

predicted_risk = float(probabilities[0][1])

# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

print("\nCODEPULSE AI - MODEL INFERENCE")
print("=" * 40)

print("Processed feature shape:", processed_features.shape)

print(
    "Probability of non-bug-inducing commit:",
    round(float(probabilities[0][0]), 4)
)

print(
    "Probability of bug-inducing commit:",
    round(predicted_risk, 4)
)

print(
    "Predicted risk percentage:",
    f"{predicted_risk:.2%}"
)

print("\nVALIDATION")
print("==========")

assert probabilities.shape == (1, 2)
assert np.isfinite(probabilities).all()
assert 0 <= predicted_risk <= 1

print("Model inference successful!")