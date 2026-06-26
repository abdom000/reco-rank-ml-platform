import uuid
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.database import engine, fetch_dataframe
from src.features.candidate_generation import (
    get_popularity_candidates,
    get_genre_candidates,
)
from src.models.save_load import load_model
from src.utils.logger import logger


FEATURE_COLS = [
    "user_num_ratings", "user_avg_rating", "user_positive_rate",
    "item_num_ratings", "item_avg_rating", "item_positive_rate",
    "item_popularity_rank", "genre_count", "release_year",
]


def get_recommendations(
    user_id: int,
    top_k: int = 10,
) -> list:
    model, metadata = load_model()

    pop_candidates = get_popularity_candidates(user_id, top_n=top_k * 5)
    genre_candidates = get_genre_candidates(user_id, top_n=top_k * 5)
    candidates = pd.concat([pop_candidates, genre_candidates], ignore_index=True)
    candidates = candidates.drop_duplicates(subset=["item_id"])
    candidates = candidates.head(top_k * 10)

    uf = fetch_dataframe(f"""
        SELECT * FROM user_features WHERE user_id = {user_id}
    """)
    if len(uf) == 0:
        logger.warning("User %d not found in user_features", user_id)
        return []

    iff = fetch_dataframe(f"""
        SELECT * FROM item_features
        WHERE item_id IN ({','.join(map(str, candidates['item_id'].tolist()))})
    """)

    cand_df = candidates.merge(uf, on="user_id", how="left")
    cand_df = cand_df.merge(iff, on="item_id", how="left")
    cand_df = cand_df.fillna(0)

    X = cand_df[FEATURE_COLS].fillna(0)
    scores = model.predict_proba(X)[:, 1]
    cand_df["score"] = scores
    cand_df = cand_df.sort_values("score", ascending=False).head(top_k)

    movies_df = fetch_dataframe(f"""
        SELECT item_id, title FROM movies
        WHERE item_id IN ({','.join(map(str, cand_df['item_id'].tolist()))})
    """)
    title_map = dict(zip(movies_df["item_id"], movies_df["title"]))

    recommendations = []
    for _, row in cand_df.iterrows():
        recommendations.append({
            "item_id": int(row["item_id"]),
            "title": title_map.get(row["item_id"], ""),
            "score": round(float(row["score"]), 4),
            "reason": "popular item and genre match",
        })

    return recommendations


def rank_candidates(
    user_id: int,
    candidate_item_ids: list[int],
) -> list:
    model, metadata = load_model()

    uf = fetch_dataframe(f"SELECT * FROM user_features WHERE user_id = {user_id}")
    if len(uf) == 0:
        return []

    item_ids_str = ",".join(map(str, candidate_item_ids))
    iff = fetch_dataframe(f"SELECT * FROM item_features WHERE item_id IN ({item_ids_str})")

    cand_df = pd.DataFrame({"user_id": user_id, "item_id": candidate_item_ids})
    cand_df = cand_df.merge(uf, on="user_id", how="left")
    cand_df = cand_df.merge(iff, on="item_id", how="left")
    cand_df = cand_df.fillna(0)

    X = cand_df[FEATURE_COLS].fillna(0)
    scores = model.predict_proba(X)[:, 1]
    cand_df["score"] = scores
    cand_df = cand_df.sort_values("score", ascending=False)

    return [
        {"item_id": int(row["item_id"]), "score": round(float(row["score"]), 4)}
        for _, row in cand_df.iterrows()
    ]


def log_prediction(
    user_id: int,
    top_k: int,
    recommendations: list,
    model_name: str,
    model_version: str,
    latency_ms: float,
):
    request_id = str(uuid.uuid4())
    items_str = ",".join(str(r["item_id"]) for r in recommendations)

    with engine.connect() as conn:
        conn.execute(
            text("""
                INSERT INTO prediction_logs (request_id, user_id, top_k, recommended_items, model_name, model_version, latency_ms)
                VALUES (:request_id, :user_id, :top_k, :recommended_items, :model_name, :model_version, :latency_ms)
            """),
            {
                "request_id": request_id,
                "user_id": user_id,
                "top_k": top_k,
                "recommended_items": items_str,
                "model_name": model_name,
                "model_version": model_version,
                "latency_ms": latency_ms,
            },
        )
        conn.commit()

    logger.info("Logged prediction for user %d (request_id=%s, latency=%.1fms)", user_id, request_id, latency_ms)
