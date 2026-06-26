import pandas as pd
from sqlalchemy import text

from src.database import engine, execute_sql
from src.utils.logger import logger
from src.utils.paths import SQL_DIR


def run_sql_feature_extraction():
    logger.info("Running user_features SQL...")
    execute_sql(str(SQL_DIR / "002_user_features.sql"))

    logger.info("Running item_features SQL...")
    execute_sql(str(SQL_DIR / "003_item_features.sql"))


def build_training_dataset() -> pd.DataFrame:
    logger.info("Building training dataset with time-based split...")
    query = """
    WITH user_item_features AS (
        SELECT
            r.user_id,
            r.item_id,
            r.rating,
            r.timestamp,
            r.is_positive,
            uf.user_num_ratings,
            uf.user_avg_rating,
            uf.user_positive_rate,
            uf.user_last_timestamp,
            iff.item_num_ratings,
            iff.item_avg_rating,
            iff.item_positive_rate,
            iff.item_popularity_rank,
            iff.genre_count,
            iff.release_year
        FROM ratings r
        JOIN user_features uf ON r.user_id = uf.user_id
        JOIN item_features iff ON r.item_id = iff.item_id
    ),
    time_split AS (
        SELECT *,
            CASE
                WHEN timestamp < (SELECT PERCENTILE_CONT(0.70) WITHIN GROUP (ORDER BY timestamp) FROM ratings)
                    THEN 'train'
                WHEN timestamp < (SELECT PERCENTILE_CONT(0.85) WITHIN GROUP (ORDER BY timestamp) FROM ratings)
                    THEN 'validation'
                ELSE 'test'
            END AS split
        FROM user_item_features
    )
    SELECT * FROM time_split ORDER BY user_id, timestamp
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    logger.info("Training dataset: %d rows (%s train, %s val, %s test)",
                len(df),
                (df.split == 'train').sum(),
                (df.split == 'validation').sum(),
                (df.split == 'test').sum())
    return df


if __name__ == "__main__":
    run_sql_feature_extraction()
    df = build_training_dataset()
    df.to_parquet("data/processed/training_dataset.parquet")
    logger.info("Dataset saved to data/processed/training_dataset.parquet")
