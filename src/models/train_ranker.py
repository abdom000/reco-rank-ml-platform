import time

import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from src.config import settings
from src.database import fetch_dataframe
from src.evaluation.classification_metrics import compute_classification_metrics
from src.models.save_load import save_model
from src.utils.logger import logger


FEATURE_COLS = [
    "user_num_ratings", "user_avg_rating", "user_positive_rate",
    "item_num_ratings", "item_avg_rating", "item_positive_rate",
    "item_popularity_rank", "genre_count", "release_year",
]


def get_training_data() -> tuple:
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
    SELECT * FROM time_split ORDER BY user_id, timestamp
    """
    df = fetch_dataframe(query)
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()
    logger.info("Train: %d, Val: %d, Test: %d", len(train), len(val), len(test))
    return train, val, test


def train_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test):
    logger.info("Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    return model


def train_hist_gradient_boost(X_train, y_train, X_val, y_val, X_test, y_test):
    logger.info("Training HistGradientBoostingClassifier...")
    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, max_depth=6, random_state=42
    )
    model.fit(X_train, y_train)
    return model


def train_catboost(X_train, y_train, X_val, y_val, X_test, y_test):
    logger.info("Training CatBoostClassifier...")
    model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        random_seed=42,
        verbose=False,
        early_stopping_rounds=30,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
    return model


def evaluate_ranker(model, X_test, y_test, model_name: str) -> dict:
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred_binary = (y_pred_proba >= 0.5).astype(int)

    cls_metrics = compute_classification_metrics(y_test.tolist(), y_pred_proba.tolist(), y_pred_binary.tolist())

    logger.info("%s: ROC-AUC=%.4f, F1=%.4f", model_name, cls_metrics["ROC-AUC"], cls_metrics["F1"])
    return cls_metrics


def train_all_rankers():
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    logger.info("Loading training data...")
    train_df, val_df, test_df = get_training_data()

    X_train = train_df[FEATURE_COLS].fillna(0)
    y_train = train_df["is_positive"].values
    X_val = val_df[FEATURE_COLS].fillna(0)
    y_val = val_df["is_positive"].values
    X_test = test_df[FEATURE_COLS].fillna(0)
    y_test = test_df["is_positive"].values

    models = [
        ("logistic_regression_ranker", train_logistic_regression, LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ("hist_gradient_boosting_ranker", train_hist_gradient_boost, HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_depth=6, random_state=42)),
        ("catboost_ranker", train_catboost, CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, random_seed=42, verbose=False, early_stopping_rounds=30)),
    ]

    best_model = None
    best_metrics = {}
    best_name = ""

    for name, trainer_fn, base_model in models:
        mlflow.set_experiment(name)
        with mlflow.start_run(run_name=name):
            start = time.time()

            if name == "logistic_regression_ranker":
                model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
                model.fit(X_train, y_train)
                params = {"max_iter": 1000, "class_weight": "balanced", "solver": "lbfgs"}
            elif name == "hist_gradient_boosting_ranker":
                model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_depth=6, random_state=42)
                model.fit(X_train, y_train)
                params = {"max_iter": 200, "learning_rate": 0.1, "max_depth": 6}
            else:
                model = CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, random_seed=42, verbose=False, early_stopping_rounds=30)
                model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
                params = {"iterations": 300, "learning_rate": 0.05, "depth": 6}

            training_time = time.time() - start
            metrics = evaluate_ranker(model, X_test, y_test, name)
            metrics["training_time_seconds"] = training_time

            mlflow.log_params({**params, "model_name": name, "dataset": "ml-100k", "split_strategy": "temporal_70_15_15"})
            mlflow.log_metrics(metrics)

            logger.info("%s logged to MLflow. Time: %.2fs", name, training_time)

            if not best_model or metrics.get("ROC-AUC", 0) > best_metrics.get("ROC-AUC", 0):
                best_model = model
                best_metrics = metrics
                best_name = name

    save_model(best_model, best_metrics, best_name)
    logger.info("Best model: %s with ROC-AUC=%.4f", best_name, best_metrics.get("ROC-AUC", 0))
    return best_model, best_metrics


def train_tuned_ranker():
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("tuned_best_ranker")

    logger.info("Loading training data for tuned model...")
    train_df, val_df, test_df = get_training_data()

    X_train = train_df[FEATURE_COLS].fillna(0)
    y_train = train_df["is_positive"].values
    X_val = val_df[FEATURE_COLS].fillna(0)
    y_val = val_df["is_positive"].values
    X_test = test_df[FEATURE_COLS].fillna(0)
    y_test = test_df["is_positive"].values

    with mlflow.start_run(run_name="tuned_catboost"):
        start = time.time()
        model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=5,
            random_seed=42,
            verbose=False,
            early_stopping_rounds=50,
        )
        model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
        training_time = time.time() - start

        metrics = evaluate_ranker(model, X_test, y_test, "tuned_catboost")
        metrics["training_time_seconds"] = training_time

        mlflow.log_params({
            "model_name": "tuned_catboost",
            "iterations": 500,
            "learning_rate": 0.03,
            "depth": 8,
            "l2_leaf_reg": 5,
            "dataset": "ml-100k",
            "split_strategy": "temporal_70_15_15",
        })
        mlflow.log_metrics(metrics)

        save_model(model, metrics, "CatBoostRanker_Tuned", "v2")
        logger.info("Tuned model saved. ROC-AUC=%.4f", metrics.get("ROC-AUC", 0))

    return model, metrics


if __name__ == "__main__":
    train_all_rankers()
    train_tuned_ranker()
