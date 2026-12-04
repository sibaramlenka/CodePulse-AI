
from pathlib import Path

import joblib

from src.git_extractor import extract_numerical_features
from src.feature_preprocessor import preprocess_commit_features


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "corrected" / "xgboost.joblib"


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# 3. COMPLETE GIT-TO-ML PREDICTION
# --------------------------------------------------

def predict_commit_risk(repository_path: str, commit_hash: str):

    print("\nSTEP 1: EXTRACTING GIT FEATURES")

    raw_features = extract_numerical_features(
        repository_path,
        commit_hash
    )

    print("Extracted features:", len(raw_features))

    for name, value in raw_features.items():
        print(f"{name}: {value}")

    if len(raw_features) != 13:
        raise ValueError(
            "Expected exactly 13 raw numerical features."
        )

    print("\nSTEP 2: PREPROCESSING FEATURES")

    processed_features = preprocess_commit_features(
        raw_features
    )

    print("Processed feature shape:", processed_features.shape)

    if processed_features.shape != (1, 13):
        raise ValueError(
            "Expected processed feature shape (1, 13)."
        )

    print("\nSTEP 3: LOADING XGBOOST MODEL")

    model = load_model()

    print("Model loaded successfully.")

    print("\nSTEP 4: PREDICTING COMMIT RISK")

    probabilities = model.predict_proba(
        processed_features
    )

    risk_probability = float(probabilities[0][1])

    prediction = int(model.predict(processed_features)[0])

    result = {
        "commit": commit_hash,
        "prediction": prediction,
        "risk_probability": risk_probability,
        "risk_percentage": round(risk_probability * 100, 2)
    }

    print("\nPREDICTION RESULT")
    print("=================")

    print("Commit:", result["commit"])
    print("Predicted class:", result["prediction"])
    print("Bug-inducing probability:", result["risk_percentage"], "%")

    if prediction == 1:
        print("Prediction: Bug-inducing commit")
    else:
        print("Prediction: Non-bug-inducing commit")

    return result


# --------------------------------------------------
# 4. INTEGRATION TEST
# --------------------------------------------------

if __name__ == "__main__":

    result = predict_commit_risk(
        repository_path=str(PROJECT_ROOT),
        commit_hash="HEAD"
    )

    assert 0.0 <= result["risk_probability"] <= 1.0
    assert result["prediction"] in (0, 1)

    print("\nINTEGRATION TEST")
    print("================")
    print("Git extraction successful.")
    print("Preprocessing successful.")
    print("Model inference successful.")
    print("All integration checks passed!")
