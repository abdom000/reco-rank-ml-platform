from src.database import execute_sql
from src.utils.logger import logger
from src.utils.paths import SQL_DIR


def build_user_features():
    logger.info("Building user features via SQL...")
    execute_sql(str(SQL_DIR / "002_user_features.sql"))
    logger.info("User features built successfully.")


if __name__ == "__main__":
    build_user_features()
