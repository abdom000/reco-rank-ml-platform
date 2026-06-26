import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

from src.database import fetch_dataframe
from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.ranking_metrics import compute_ranking_metrics, K_VALUES
from src.config import settings
from src.utils.logger import logger
from src.utils.paths import ARTIFACTS_MODELS


class PopularityBaseline:
    def __init__(self):
        self.item_scores = None
        self.default_score = 0.0

    def fit(self, ratings_df: pd.DataFrame):
        logger.info("Fitting PopularityBaseline...")
        self.item_scores = ratings_df.groupby("item_id")["rating"].mean().to_dict()
        self.default_score = ratings_df["rating"].mean()

    def predict_rating(self, item_id: int) -> float:
        return self.item_scores.get(item_id, self.default_score)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_rating(iid) for iid in df["item_id"]])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        ratings = self.predict(df)
        proba = (ratings - 1) / 4
        proba = np.clip(proba, 0, 1)
        return np.column_stack([1 - proba, proba])


def train_popularity():
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("popularity_baseline")

    with mlflow.start_run(run_name="popularity_baseline"):
        logger.info("Loading data for popularity baseline...")
        train_df = fetch_dataframe("""
            WITH time_split AS (
                SELECT *,
                    CASE
                        WHEN timestamp < (SELECT PERCENTILE_CONT(0.70) WITHIN GROUP (ORDER BY timestamp) FROM ratings)
                            THEN 'train'
                        ELSE 'other'
                    END AS split
                FROM ratings
            )
            SELECT * FROM time_split WHERE split = 'train'
        """)

        test_df = fetch_dataframe("""
            WITH time_split AS (
                SELECT *,
                    CASE
                        WHEN timestamp < (SELECT PERCENTILE_CONT(0.70) WITHIN GROUP (ORDER BY timestamp) FROM ratings)
                            THEN 'train'
                        WHEN timestamp < (SELECT PERCENTILE_CONT(0.85) WITHIN GROUP (ORDER BY timestamp) FROM ratings)
                            THEN 'val'
                        ELSE 'test'
                    END AS split
                FROM ratings
            )
            SELECT * FROM time_split WHERE split = 'test'
        """)

        model = PopularityBaseline()
        model.fit(train_df)

        y_test = test_df["is_positive"].values
        y_pred_proba = model.predict_proba(test_df)[:, 1]
        y_pred_binary = (y_pred_proba >= 0.5).astype(int)

        cls_metrics = compute_classification_metrics(y_test.tolist(), y_pred_proba.tolist(), y_pred_binary.tolist())

        mlflow.log_params({"model_type": "PopularityBaseline", "strategy": "mean_rating"})
        mlflow.log_metrics(cls_metrics)

        logger.info("PopularityBaseline results: ROC-AUC=%.4f", cls_metrics["ROC-AUC"])

        return model, cls_metrics


if __name__ == "__main__":
    train_popularity()
