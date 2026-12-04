

import sys
import numpy as np
from pathlib import Path

# Add project root to Python import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.git_extractor import (
    extract_commit_message,
    extract_numerical_features
)

from src.feature_preprocessor import (
    preprocess_commit_features
)

from src.codebert_embedder import (
    generate_codebert_embedding
)

from src.hybrid_explainer import (
    explain_hybrid_commit
)


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_NUMERICAL_FEATURES = 13
EXPECTED_CODEBERT_FEATURES = 768
EXPECTED_HYBRID_FEATURES = 781

# --------------------------------------------------
# 2. BUILD HYBRID FEATURE VECTOR
# --------------------------------------------------

def build_hybrid_feature_vector(
    repository_path: str,
    commit_hash: str
) -> tuple[np.ndarray, dict]:

    repository_path = str(
        Path(repository_path).resolve()
    )

    # STEP 1: Extract commit message.
    commit_message = extract_commit_message(
        repository_path,
        commit_hash
    )

    # STEP 2: Extract 13 raw numerical features.
    raw_features = extract_numerical_features(
        repository_path,
        commit_hash
    )

    if len(raw_features) != EXPECTED_NUMERICAL_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_NUMERICAL_FEATURES} numerical features, "
            f"received {len(raw_features)}."
        )

    # STEP 3: Preprocess numerical features.
    processed_features = preprocess_commit_features(
        raw_features
    )

    numerical_vector = processed_features.to_numpy(
        dtype=np.float32
    ).reshape(-1)

    if numerical_vector.shape != (EXPECTED_NUMERICAL_FEATURES,):
        raise ValueError(
            f"Unexpected numerical feature shape: "
            f"{numerical_vector.shape}"
        )

    # STEP 4: Generate CodeBERT embedding.
    codebert_embedding = generate_codebert_embedding(
        commit_message
    )

    if codebert_embedding.shape != (EXPECTED_CODEBERT_FEATURES,):
        raise ValueError(
            f"Unexpected CodeBERT embedding shape: "
            f"{codebert_embedding.shape}"
        )

    # STEP 5: Combine CodeBERT and numerical features.
    # Training order: 768 embeddings followed by 13 numerical features.
    hybrid_features = np.concatenate(
        [
            codebert_embedding,
            numerical_vector
        ]
    ).astype(np.float32)

    # STEP 6: Validate final feature vector.
    if hybrid_features.shape != (EXPECTED_HYBRID_FEATURES,):
        raise ValueError(
            f"Expected {EXPECTED_HYBRID_FEATURES} hybrid features, "
            f"received {hybrid_features.shape}."
        )

    if not np.isfinite(hybrid_features).all():
        raise ValueError(
            "Hybrid feature vector contains invalid values."
        )

    return hybrid_features, raw_features

# --------------------------------------------------
# 3. COMPLETE GIT-TO-HYBRID PREDICTION
# --------------------------------------------------

def analyze_git_commit(
    repository_path: str,
    commit_hash: str
) -> dict:

    # STEP 1: Build hybrid features.
    hybrid_features, raw_features = build_hybrid_feature_vector(
        repository_path,
        commit_hash
    )

    # STEP 2: Generate prediction and SHAP explanation.
    explanation = explain_hybrid_commit(
        hybrid_features
    )

    risk_probability = float(
        explanation["predicted_risk"]
    )

    # STEP 3: Classify risk for display.
    if risk_probability >= 0.70:
        risk_level = "High"
    elif risk_probability >= 0.40:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    # STEP 4: Prepare final result.
    result = {
        "commit": commit_hash,
        "feature_count": int(len(hybrid_features)),
        "predicted_bug_risk": risk_probability,
        "risk_percentage": round(
            risk_probability * 100,
            2
        ),
        "risk_level": risk_level,
        "raw_numerical_features": raw_features,
        "numerical_explanations": explanation[
            "numerical_explanations"
        ],
        "codebert_positive_contribution": explanation[
            "codebert_positive_contribution"
        ],
        "codebert_negative_contribution": explanation[
            "codebert_negative_contribution"
        ]
    }

    return result

# --------------------------------------------------
# 4. MANUAL INTEGRATION TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("\nCODEPULSE AI - GIT TO HYBRID PIPELINE")
    print("=====================================")

    result = analyze_git_commit(
        repository_path=str(PROJECT_ROOT),
        commit_hash="HEAD"
    )

    print("\nPREDICTION RESULT")
    print("=================")

    print("Commit:", result["commit"])

    print(
        "Feature count:",
        result["feature_count"]
    )

    print(
        "Bug-inducing risk:",
        result["risk_percentage"],
        "%"
    )

    print(
        "Risk level:",
        result["risk_level"]
    )

    print("\nTOP NUMERICAL EXPLANATIONS")
    print("=========================")

    for item in result["numerical_explanations"][:5]:

        print(
            f'{item["name"]}: '
            f'{item["impact"]} '
            f'(SHAP: {item["shap_value"]:.4f})'
        )

    print("\nCODEBERT CONTRIBUTIONS")
    print("======================")

    print(
        "Positive contribution:",
        result["codebert_positive_contribution"]
    )

    print(
        "Negative contribution:",
        result["codebert_negative_contribution"]
    )

    print("\nIntegration completed successfully.")