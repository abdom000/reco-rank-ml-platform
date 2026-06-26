from pydantic import BaseModel, Field, ConfigDict


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    model_version: str
    trained_at: str
    metrics: dict


class RecommendRequest(BaseModel):
    user_id: int = Field(..., ge=1, description="User ID")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of items to recommend")


class RecommendItem(BaseModel):
    item_id: int
    title: str
    score: float
    reason: str


class RecommendResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    user_id: int
    model_version: str
    recommendations: list[RecommendItem]
    latency_ms: float


class RankRequest(BaseModel):
    user_id: int = Field(..., ge=1)
    candidate_item_ids: list[int] = Field(..., min_length=1, max_length=200)


class RankItem(BaseModel):
    item_id: int
    score: float


class RankResponse(BaseModel):
    user_id: int
    ranked_items: list[RankItem]
    latency_ms: float
