from fastapi import FastAPI, HTTPException

from src.api.dependencies import get_model_metadata, model_is_loaded
from src.api.recommender_service import recommend, rank
from src.api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    RecommendRequest,
    RecommendResponse,
    RankRequest,
    RankResponse,
)
from src.utils.logger import logger

app = FastAPI(
    title="RecoRank ML Platform",
    description="Recommendation and Ranking ML Platform API",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=model_is_loaded(),
        model_version=get_model_metadata().get("model_version", "v1"),
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    metadata = get_model_metadata()
    return ModelInfoResponse(
        model_name=metadata.get("model_name", "unknown"),
        model_version=metadata.get("model_version", "v1"),
        trained_at=metadata.get("trained_at", "unknown"),
        metrics=metadata.get("metrics", {}),
    )


@app.post("/recommend", response_model=RecommendResponse)
def recommend_endpoint(req: RecommendRequest):
    if not model_is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded. Train a model first.")

    logger.info("Recommend request: user_id=%d, top_k=%d", req.user_id, req.top_k)

    try:
        result = recommend(user_id=req.user_id, top_k=req.top_k)
        return result
    except Exception as e:
        logger.error("Recommendation failed: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")


@app.post("/rank", response_model=RankResponse)
def rank_endpoint(req: RankRequest):
    if not model_is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded. Train a model first.")

    logger.info("Rank request: user_id=%d, candidates=%d", req.user_id, len(req.candidate_item_ids))

    try:
        result = rank(user_id=req.user_id, candidate_item_ids=req.candidate_item_ids)
        return result
    except Exception as e:
        logger.error("Ranking failed: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Ranking failed: {str(e)}")
