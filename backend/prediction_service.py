
import time

from src.hybrid_explainer import predict_hybrid_commit
from backend.logger import logger


def predict_commit_risk(features: list[float]) -> float:

    start_time = time.perf_counter()

    logger.info(
        "Commit risk prediction started. Feature count: %d",
        len(features)
    )

    try:
        predicted_risk = predict_hybrid_commit(features)

        processing_time = time.perf_counter() - start_time

        logger.info(
            "Commit risk prediction successful. "
            "Risk: %.4f | Processing time: %.4f seconds",
            predicted_risk,
            processing_time
        )

        return predicted_risk

    except Exception:
        logger.exception("Commit risk prediction failed.")
        raise
