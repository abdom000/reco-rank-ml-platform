import pandas as pd
from sqlalchemy import text

from src.database import engine
from src.data.download_data import download_movielens_100k
from src.utils.logger import logger
from src.utils.paths import DATA_RAW


def extract_release_year(title: str) -> int:
    if title.endswith(")") and "(" in title:
        year_str = title.split("(")[-1].replace(")", "").strip()
        if year_str.isdigit() and len(year_str) == 4:
            return int(year_str)
    return 0


def load_genre_names(genre_path: str) -> list[str]:
    genres = pd.read_csv(genre_path, sep="|", header=None, encoding="latin-1")
    return genres[0].tolist()


def load_users(u_dat_path: str) -> pd.DataFrame:
    cols = ["user_id", "age", "gender", "occupation", "zip_code"]
    df = pd.read_csv(u_dat_path, sep="|", names=cols, encoding="latin-1")
    return df[["user_id", "gender", "age", "occupation", "zip_code"]]


def load_movies(m_dat_path: str, genre_path: str) -> pd.DataFrame:
    genre_names = load_genre_names(genre_path)
    n_genres = len(genre_names)
    all_cols = ["item_id", "title", "release_date", "video_release_date", "imdb_url"]
    all_cols += [f"g_{i}" for i in range(n_genres)]
    df = pd.read_csv(m_dat_path, sep="|", names=all_cols, encoding="latin-1")
    df["release_year"] = df["title"].apply(extract_release_year)
    genre_cols = [f"g_{i}" for i in range(n_genres)]
    df["genres"] = df[genre_cols].apply(
        lambda row: "|".join(genre_names[i] for i, v in enumerate(row) if v == 1),
        axis=1,
    )
    return df[["item_id", "title", "genres", "release_year"]]


def load_ratings(r_dat_path: str) -> pd.DataFrame:
    cols = ["user_id", "item_id", "rating", "timestamp"]
    df = pd.read_csv(r_dat_path, sep="\t", names=cols, encoding="latin-1")
    df["is_positive"] = (df["rating"] >= 4).astype(int)
    return df


def load_to_postgres():
    data_dir = download_movielens_100k()
    base = str(data_dir)

    from src.utils.paths import SQL_DIR
    with open(SQL_DIR / "001_create_tables.sql") as f:
        init_sql = f.read()
    with engine.connect() as conn:
        for statement in init_sql.split(";"):
            stmt = statement.strip()
            if stmt:
                conn.execute(text(stmt + ";"))
        conn.commit()

    logger.info("Loading users...")
    users_df = load_users(f"{base}/u.user")
    users_df.to_sql("users", engine, if_exists="append", index=False, method=None, chunksize=500)
    logger.info("Loaded %d users", len(users_df))

    logger.info("Loading movies...")
    movies_df = load_movies(f"{base}/u.item", f"{base}/u.genre")
    movies_df.to_sql("movies", engine, if_exists="append", index=False, method=None, chunksize=500)
    logger.info("Loaded %d movies", len(movies_df))

    logger.info("Loading ratings...")
    ratings_df = load_ratings(f"{base}/u.data")
    ratings_df.to_sql("ratings", engine, if_exists="append", index=False, method=None, chunksize=500)
    logger.info("Loaded %d ratings", len(ratings_df))

    with engine.connect() as conn:
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_ratings_user_id ON ratings(user_id);
        """))
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_ratings_item_id ON ratings(item_id);
        """))
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_ratings_timestamp ON ratings(timestamp);
        """))
        conn.commit()

    logger.info("Data loading complete.")


if __name__ == "__main__":
    load_to_postgres()
