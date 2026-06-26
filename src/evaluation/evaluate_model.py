import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.database import fetch_dataframe
from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.ranking_metrics import compute_ranking_metrics, K_VALUES
from src.models.save_load import load_model
from src.utils.logger import logger
from src.utils.paths import ARTIFACTS_METRICS, ARTIFACTS_MODELS


def get_test_data(split: str = "test") -> pd.DataFrame:
    query = """
    WITH user_item_features AS (
        SELECT
            r.user_id, r.item_id, r.rating, r.timestamp, r.is_positive,
            uf.user_num_ratings, uf.user_avg_rating, uf.user_positive_rate,
            uf.user_last_timestamp,
            iff.item_num_ratings, iff.item_avg_rating, iff.item_positive_rate,
            iff.item_popularity_rank, iff.genre_count, iff.release_year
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
    SELECT * FROM time_split WHERE split = :split
    """
    return fetch_dataframe(query.replace(":split", f"'{split}'"))


def evaluate():
    logger.info("Loading test data...")
    test_df = get_test_data("test")
    logger.info("Test set: %d rows", len(test_df))

    model, metadata = load_model()
    logger.info("Loaded model: %s", metadata.get("model_name", "unknown"))

    feature_cols = [
        "user_num_ratings", "user_avg_rating", "user_positive_rate",
        "item_num_ratings", "item_avg_rating", "item_positive_rate",
        "item_popularity_rank", "genre_count", "release_year",
    ]

    X_test = test_df[feature_cols].fillna(0)
    y_test = test_df["is_positive"].values

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred_binary = (y_pred_proba >= 0.5).astype(int)

    cls_metrics = compute_classification_metrics(y_test.tolist(), y_pred_proba.tolist(), y_pred_binary.tolist())

    logger.info("Classification metrics: ROC-AUC=%.4f, Log Loss=%.4f, F1=%.4f",
                cls_metrics["ROC-AUC"], cls_metrics["Log Loss"], cls_metrics["F1"])

    ranking_results = evaluate_ranking(test_df, model, feature_cols)
    all_metrics = {**cls_metrics, **ranking_results}
    logger.info("Ranking metrics computed for K=%s", K_VALUES)

    results_path = ARTIFACTS_METRICS / "results.csv"
    pd.DataFrame([all_metrics]).to_csv(results_path, index=False)
    logger.info("Results saved to %s", results_path)

    import json
    meta_path = ARTIFACTS_METRICS.parent / "models" / "model_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        meta["metrics"] = {
            "roc_auc": round(float(all_metrics.get("ROC-AUC", 0)), 4),
            "precision_at_10": round(float(all_metrics.get("Precision@10", 0)), 4),
            "ndcg_at_10": round(float(all_metrics.get("NDCG@10", 0)), 4),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    return all_metrics


def evaluate_ranking(test_df: pd.DataFrame, model, feature_cols: list) -> dict:
    feature_cols = [
        "user_num_ratings", "user_avg_rating", "user_positive_rate",
        "item_num_ratings", "item_avg_rating", "item_positive_rate",
        "item_popularity_rank", "genre_count", "release_year",
    ]

    from src.features.candidate_generation import get_popularity_candidates

    all_relevant = {}
    all_user_features = {}
    all_user_test_items = {}
    item_features_df = fetch_dataframe(
        "SELECT item_id, item_num_ratings, item_avg_rating, item_positive_rate, "
        "item_popularity_rank, genre_count, release_year FROM item_features"
    )

    for _, row in test_df.iterrows():
        uid = row["user_id"]
        iid = row["item_id"]
        if uid not in all_relevant:
            all_relevant[uid] = set()
            all_user_test_items[uid] = []
        all_relevant[uid].add(iid)
        all_user_test_items[uid].append(iid)

    for _, row in test_df.iterrows():
        uid = row["user_id"]
        if uid not in all_user_features:
            all_user_features[uid] = {
                "user_num_ratings": row["user_num_ratings"],
                "user_avg_rating": row["user_avg_rating"],
                "user_positive_rate": row["user_positive_rate"],
            }

    y_true_list = []
    y_pred_list = []

    for uid in all_relevant:
        y_true = list(all_relevant[uid])
        try:
            pop_df = get_popularity_candidates(int(uid), top_n=80)
        except Exception:
            continue

        candidate_ids = set(pop_df["item_id"].tolist())
        candidate_ids.update(y_true)
        candidate_ids = list(candidate_ids)
        candidate_ids = candidate_ids[:100]

        relevant_in_candidates = [iid for iid in y_true if iid in candidate_ids]
        if len(relevant_in_candidates) == 0:
            continue

        cand_df = pd.DataFrame({"user_id": uid, "item_id": candidate_ids})
        uf_row = all_user_features.get(uid, {})
        for col, val in uf_row.items():
            cand_df[col] = val
        cand_df = cand_df.merge(item_features_df, on="item_id", how="left")
        cand_df = cand_df.fillna(0)

        X_cand = cand_df[feature_cols].fillna(0)
        scores = model.predict_proba(X_cand)[:, 1]
        cand_df["score"] = scores
        cand_df = cand_df.sort_values("score", ascending=False)
        y_pred = cand_df["item_id"].tolist()

        y_true_list.append(y_true)
        y_pred_list.append(y_pred)

    if len(y_true_list) == 0:
        logger.warning("No users with relevant items in candidates. Returning zeros.")
        return {f"{metric}@{k}": 0.0 for metric in ["Precision", "Recall", "NDCG", "MAP", "HitRate"] for k in K_VALUES}

    ranking_metrics = compute_ranking_metrics(y_true_list, y_pred_list, k_values=K_VALUES)
    return ranking_metrics


if __name__ == "__main__":
    metrics = evaluate()
    print("\n=== Evaluation Results ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
