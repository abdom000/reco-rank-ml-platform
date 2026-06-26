from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, declarative_base

from src.config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def execute_sql(sql_path: str):
    with open(sql_path) as f:
        query = text(f.read())
    with engine.connect() as conn:
        conn.execute(query)
        conn.commit()


def execute_raw(sql: str):
    with engine.connect() as conn:
        result = conn.execute(text(sql))
        conn.commit()
        return result


def fetch_dataframe(sql: str):
    import pandas as pd
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)
