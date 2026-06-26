import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.config import settings
from src.database import fetch_dataframe
from src.evaluation.classification_metrics import compute_classification_metrics
from src.utils.logger import logger


class ItemBasedCF:
    def __init__(self, k_similar: int = 20):
        self.k_similar = k_similar
        self.user_item_matrix = None
        self.item_similarity = None
        self.item_ids = None
        self.global_mean = 0.0

    def fit(self, ratings_df: pd.DataFrame):
        logger.info("Fitting ItemBasedCF with k_similar=%d...", self.k_similar)
        self.global_mean = ratings_df["rating"].mean()
        pivot = ratings_df.pivot_table(
            index="user_id", columns="item_id", values="rating"
        ).fillna(0)
        self.user_item_matrix = pivot
        self.item_ids = pivot.columns.tolist()
        self.item_similarity = cosine_similarity(pivot.values.T)
        logger.info("Item similarity matrix shape: %s", self.item_similarity.shape)

    def predict_rating(self, user_id: int, item_id: int) -> float:
        if self.user_item_matrix is None:
            return self.global_mean
        if item_id not in self.item_ids:
            return self.global_mean
        if user_id not in self.user_item_matrix.index:
            return self.global_mean

        item_idx = self.item_ids.index(item_id)
        user_ratings = self.user_item_matrix.loc[user_id].values
        sim = self.item_similarity[item_idx]
        rated_items = np.where(user_ratings > 0)[0]

        if len(rated_items) == 0:
            return self.global_mean

        sim_scores = sim[rated_items]
        top_k = np.argsort(sim_scores)[-self.k_similar:]
        top_k_sim = sim_scores[top_k]
        top_k_ratings = user_ratings[rated_items[top_k]]

        if top_k_sim.sum() > 0:
            return np.dot(top_k_sim, top_k_ratings) / top_k_sim.sum()
        return self.global_mean

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([
            self.predict_rating(row["user_id"], row["item_id"])
            for _, row in df.iterrows()
        ])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        ratings = self.predict(df)
        proba = (ratings - 1) / 4
        proba = np.clip(proba, 0, 1)
        return np.column_stack([1 - proba, proba])


def train_cf():
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("collaborative_filtering")

    with mlflow.start_run(run_name="item_based_cf"):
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

        model = ItemBasedCF(k_similar=20)
        model.fit(train_df)

        y_test = test_df["is_positive"].values
        y_pred_proba = model.predict_proba(test_df)[:, 1]
        y_pred_binary = (y_pred_proba >= 0.5).astype(int)

        cls_metrics = compute_classification_metrics(y_test.tolist(), y_pred_proba.tolist(), y_pred_binary.tolist())

        mlflow.log_params({"model_type": "ItemBasedCF", "k_similar": 20, "similarity": "cosine"})
        mlflow.log_metrics(cls_metrics)

        logger.info("ItemBasedCF results: ROC-AUC=%.4f", cls_metrics["ROC-AUC"])
        return model, cls_metrics


if __name__ == "__main__":
    train_cf()
