import json
import pickle
from datetime import date
from pathlib import Path
from typing import Any

from src.config import settings
from src.utils.logger import logger
from src.utils.paths import ARTIFACTS_MODELS


def save_model(model: Any, metrics: dict, model_name: str, model_version: str = None) -> Path:
    model_path = ARTIFACTS_MODELS / "best_ranker.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved to %s", model_path)

    if model_version is None:
        model_version = settings.model_version

    metadata = {
        "model_name": model_name,
        "model_version": model_version,
        "trained_at": str(date.today()),
        "metrics": {
            "roc_auc": metrics.get("ROC-AUC", 0.0),
            "precision_at_10": metrics.get("Precision@10", 0.0),
            "ndcg_at_10": metrics.get("NDCG@10", 0.0),
        },
    }
    meta_path = ARTIFACTS_MODELS / "model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Model metadata saved to %s", meta_path)
    return model_path


def load_model():
    model_path = settings.model_path
    if not Path(model_path).exists():
        model_path = str(ARTIFACTS_MODELS / "best_ranker.pkl")
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    meta_path = str(ARTIFACTS_MODELS / "model_metadata.json")
    metadata = {}
    if Path(meta_path).exists():
        with open(meta_path) as f:
            metadata = json.load(f)

    logger.info("Model loaded from %s", model_path)
    return model, metadata
