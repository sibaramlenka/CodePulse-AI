
import time

from src.hybrid_explainer import explain_hybrid_commit
from backend.logger import logger


def explain_commit_risk(features: list[float]) -> dict:
    """
    Generate bug risk prediction and SHAP explanations.
    """

    start_time = time.perf_counter()

    logger.info(
        "Commit explanation started. Feature count: %d",
        len(features)
    )

    try:
        result = explain_hybrid_commit(features)

        increasing = [
            item
            for item in result["numerical_explanations"]
            if item["shap_value"] > 0
        ][:3]

        decreasing = [
            item
            for item in result["numerical_explanations"]
            if item["shap_value"] < 0
        ][:3]

        explanation = {
            "predicted_risk": result["predicted_risk"],
            "risk_increasing_factors": increasing,
            "risk_decreasing_factors": decreasing,
            "codebert_contribution": {
                "positive": result["codebert_positive_contribution"],
                "negative": result["codebert_negative_contribution"]
            }
        }

        processing_time = time.perf_counter() - start_time

        logger.info(
            "Commit explanation generated successfully. "
            "Risk: %.4f | Increasing factors: %d | "
            "Decreasing factors: %d | Processing time: %.4f seconds",
            explanation["predicted_risk"],
            len(increasing),
            len(decreasing),
            processing_time
        )

        return explanation

    except Exception:
        logger.exception("Commit explanation generation failed.")
        raise
