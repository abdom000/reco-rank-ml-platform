import json
from pathlib import Path

from src.config import settings
from src.utils.paths import ARTIFACTS_MODELS


def get_model_metadata() -> dict:
    meta_path = ARTIFACTS_MODELS / "model_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            return json.load(f)
    return {
        "model_name": "unknown",
        "model_version": settings.model_version,
        "trained_at": "unknown",
        "metrics": {},
    }


def model_is_loaded() -> bool:
    model_path = settings.model_path
    if not Path(model_path).exists():
        model_path = str(ARTIFACTS_MODELS / "best_ranker.pkl")
    return Path(model_path).exists()
