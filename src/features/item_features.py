from src.database import execute_sql
from src.utils.logger import logger
from src.utils.paths import SQL_DIR


def build_item_features():
    logger.info("Building item features via SQL...")
    execute_sql(str(SQL_DIR / "003_item_features.sql"))
    logger.info("Item features built successfully.")


if __name__ == "__main__":
    build_item_features()
