import numpy as np
import pandas as pd


def build_interaction_features(
    candidates: pd.DataFrame,
    user_features: pd.DataFrame,
    item_features: pd.DataFrame,
) -> pd.DataFrame:
    df = candidates.merge(user_features, on="user_id", how="left")
    df = df.merge(item_features, on="item_id", how="left")

    df["rating_diff"] = df["user_avg_rating"] - df["item_avg_rating"]
    df["rating_diff"] = df["rating_diff"].fillna(0)

    df["score_rank_ratio"] = df["candidate_score"] / (df["item_popularity_rank"] + 1)
    df["score_rank_ratio"] = df["score_rank_ratio"].fillna(0)

    df["user_positive_rate"] = df["user_positive_rate"].fillna(0)
    df["item_positive_rate"] = df["item_positive_rate"].fillna(0)

    return df
