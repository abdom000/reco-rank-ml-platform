import numpy as np
import pandas as pd
from sqlalchemy import text

from src.database import engine, fetch_dataframe
from src.utils.logger import logger


def get_popularity_candidates(user_id: int, top_n: int = 100) -> pd.DataFrame:
    query = """
    SELECT
        iff.item_id,
        iff.item_num_ratings AS candidate_score,
        'popularity' AS candidate_source
    FROM item_features iff
    WHERE iff.item_id NOT IN (
        SELECT r.item_id FROM ratings r WHERE r.user_id = :uid
    )
    ORDER BY iff.item_num_ratings DESC
    LIMIT :top_n
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn, params={"uid": user_id, "top_n": top_n})
    df["user_id"] = user_id
    return df


def get_genre_candidates(user_id: int, top_n: int = 100) -> pd.DataFrame:
    query = """
    WITH user_genres AS (
        SELECT UNNEST(STRING_TO_ARRAY(m.genres, '|')) AS genre
        FROM ratings r
        JOIN movies m ON r.item_id = m.item_id
        WHERE r.user_id = :uid AND r.rating >= 4
        GROUP BY genre
        ORDER BY COUNT(*) DESC
        LIMIT 3
    ),
    candidate_items AS (
        SELECT DISTINCT m2.item_id,
            COUNT(DISTINCT ug.genre) AS genre_match_count,
            'genre_similarity' AS candidate_source
        FROM movies m2
        CROSS JOIN user_genres ug
        WHERE STRING_TO_ARRAY(m2.genres, '|') @> ARRAY[ug.genre]
            AND m2.item_id NOT IN (
                SELECT r2.item_id FROM ratings r2 WHERE r2.user_id = :uid
            )
        GROUP BY m2.item_id
        ORDER BY genre_match_count DESC, m2.item_id
        LIMIT :top_n
    )
    SELECT
        ci.item_id,
        ci.genre_match_count::FLOAT AS candidate_score,
        ci.candidate_source
    FROM candidate_items ci
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn, params={"uid": user_id, "top_n": top_n})
    df["user_id"] = user_id
    return df


def generate_all_candidates(top_n: int = 100) -> pd.DataFrame:
    logger.info("Generating candidates for all users...")
    user_ids = fetch_dataframe("SELECT DISTINCT user_id FROM ratings")["user_id"].tolist()
    all_candidates = []

    for uid in user_ids:
        pop_df = get_popularity_candidates(uid, top_n=top_n // 2)
        genre_df = get_genre_candidates(uid, top_n=top_n // 2)
        combined = pd.concat([pop_df, genre_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["user_id", "item_id"])
        combined = combined.sort_values("candidate_score", ascending=False).head(top_n)
        all_candidates.append(combined)

    result = pd.concat(all_candidates, ignore_index=True)
    logger.info("Generated %d candidate pairs for %d users", len(result), len(user_ids))
    return result


if __name__ == "__main__":
    candidates = generate_all_candidates()
    candidates.to_parquet("data/processed/candidates.parquet")
    logger.info("Candidates saved to data/processed/candidates.parquet")
