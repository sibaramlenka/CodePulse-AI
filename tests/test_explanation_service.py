
from pathlib import Path

import numpy as np
import pytest

from backend.explanation_service import explain_commit_risk
from backend.logger import LOG_FILE


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VALIDATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "hybrid"
    / "final"
    / "X_validation.npy"
)


@pytest.mark.integration
def test_explanation_service():

    print("\nEXPLANATION SERVICE TEST")
    print("=" * 40)

    X_val = np.load(VALIDATION_PATH)

    features = X_val[42]

    print("Feature count:", len(features))

    result = explain_commit_risk(features)

    assert 0.0 <= result["predicted_risk"] <= 1.0
    assert len(result["risk_increasing_factors"]) <= 3
    assert len(result["risk_decreasing_factors"]) <= 3

    print(
        f"\nPredicted risk: "
        f"{result['predicted_risk']:.2%}"
    )

    print("\nRisk-increasing factors:")
    for item in result["risk_increasing_factors"]:
        print(item["name"], item["shap_value"])

    print("\nRisk-decreasing factors:")
    for item in result["risk_decreasing_factors"]:
        print(item["name"], item["shap_value"])

    assert LOG_FILE.exists()

    log_content = LOG_FILE.read_text(encoding="utf-8")

    assert "Commit explanation started" in log_content
    assert "Commit explanation generated successfully" in log_content

    print("\nExplanation and logging tests passed!")


if __name__ == "__main__":
    test_explanation_service()
