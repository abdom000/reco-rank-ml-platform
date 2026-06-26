import time

from src.api.dependencies import get_model_metadata
from src.models.predict import get_recommendations, rank_candidates, log_prediction
from src.utils.logger import logger


def recommend(user_id: int, top_k: int = 10) -> dict:
    start = time.time()
    recommendations = get_recommendations(user_id, top_k)
    latency_ms = round((time.time() - start) * 1000, 2)

    metadata = get_model_metadata()
    model_name = metadata.get("model_name", "unknown")
    model_version = metadata.get("model_version", "v1")

    log_prediction(
        user_id=user_id,
        top_k=top_k,
        recommendations=recommendations,
        model_name=model_name,
        model_version=model_version,
        latency_ms=latency_ms,
    )

    logger.info("Recommendation for user %d: %d items in %.1fms", user_id, len(recommendations), latency_ms)

    return {
        "user_id": user_id,
        "model_version": model_version,
        "recommendations": recommendations,
        "latency_ms": latency_ms,
    }


def rank(user_id: int, candidate_item_ids: list[int]) -> dict:
    start = time.time()
    ranked = rank_candidates(user_id, candidate_item_ids)
    latency_ms = round((time.time() - start) * 1000, 2)

    logger.info("Ranked %d candidates for user %d in %.1fms", len(candidate_item_ids), user_id, latency_ms)

    metadata = get_model_metadata()
    return {
        "user_id": user_id,
        "ranked_items": ranked,
        "latency_ms": latency_ms,
    }
