
from pathlib import Path
import numpy as np

from backend.prediction_service import predict_commit_risk
from backend.logger import LOG_FILE


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load real hybrid validation features
VALIDATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "hybrid"
    / "final"
    / "X_validation.npy"
)


def test_prediction_service():

    print("\nHYBRID PREDICTION SERVICE TEST")
    print("=" * 40)

    # Step 1: Load validation data
    X_val = np.load(VALIDATION_PATH)

    print("Validation data shape:", X_val.shape)

    # Step 2: Select validation sample 42
    features = X_val[42]

    print("Selected sample: 42")
    print("Feature count:", len(features))

    # Step 3: Call actual backend service
    risk = predict_commit_risk(features)

    # Step 4: Validate prediction
    assert 0.0 <= risk <= 1.0

    print(f"\nPredicted risk: {risk:.2%}")

    # Step 5: Verify log file
    assert LOG_FILE.exists()

    log_content = LOG_FILE.read_text(encoding="utf-8")

    assert "Commit risk prediction started" in log_content
    assert "Commit risk prediction successful" in log_content

    print("\nLogging verification passed!")
    print("Prediction service test completed successfully!")


if __name__ == "__main__":
    test_prediction_service()
