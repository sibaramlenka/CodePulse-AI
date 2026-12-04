
from pathlib import Path

import numpy as np
import pytest

from src.git_hybrid_pipeline import (
    build_hybrid_feature_vector,
    analyze_git_commit
)


# --------------------------------------------------
# 1. TEST CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_FEATURE_COUNT = 781


# --------------------------------------------------
# 2. TEST HYBRID FEATURE GENERATION
# --------------------------------------------------

@pytest.mark.integration
def test_hybrid_feature_generation():

    hybrid_features, raw_features = build_hybrid_feature_vector(
        repository_path=str(PROJECT_ROOT),
        commit_hash="HEAD"
    )

    # Check the number of raw numerical features.
    assert len(raw_features) == 13

    # Check the combined feature dimensions.
    assert hybrid_features.shape == (
        EXPECTED_FEATURE_COUNT,
    )

    # Check the data type.
    assert hybrid_features.dtype == np.float32

    # Check for invalid numerical values.
    assert np.isfinite(hybrid_features).all()


# --------------------------------------------------
# 3. TEST COMPLETE GIT-TO-HYBRID PREDICTION
# --------------------------------------------------

@pytest.mark.integration
def test_complete_hybrid_prediction():

    result = analyze_git_commit(
        repository_path=str(PROJECT_ROOT),
        commit_hash="HEAD"
    )

    # Check result structure.
    assert isinstance(result, dict)

    # Check commit information.
    assert result["commit"] == "HEAD"

    # Check feature count.
    assert result["feature_count"] == EXPECTED_FEATURE_COUNT

    # Check predicted probability.
    assert 0.0 <= result["predicted_bug_risk"] <= 1.0

    # Check risk percentage.
    assert 0.0 <= result["risk_percentage"] <= 100.0

    # Check risk classification.
    assert result["risk_level"] in (
        "Low",
        "Medium",
        "High"
    )

    # Check SHAP numerical explanations.
    assert isinstance(
        result["numerical_explanations"],
        list
    )

    assert len(result["numerical_explanations"]) == 13

    # Check CodeBERT contribution fields.
    assert np.isfinite(
        result["codebert_positive_contribution"]
    )

    assert np.isfinite(
        result["codebert_negative_contribution"]
    )
