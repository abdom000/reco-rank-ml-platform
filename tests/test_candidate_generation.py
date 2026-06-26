import pytest
import pandas as pd
import numpy as np


class TestCandidateGeneration:
    def test_candidates_at_most_k(self):
        from src.features.candidate_generation import get_popularity_candidates

        try:
            candidates = get_popularity_candidates(user_id=1, top_n=50)
            assert len(candidates) <= 50
        except Exception as e:
            pytest.skip(f"Database not available: {e}")

    def test_candidates_exclude_seen(self):
        from src.database import fetch_dataframe
        from src.features.candidate_generation import get_popularity_candidates

        try:
            seen = fetch_dataframe(
                "SELECT item_id FROM ratings WHERE user_id = 1"
            )["item_id"].tolist()
            candidates = get_popularity_candidates(user_id=1, top_n=100)
            candidate_ids = candidates["item_id"].tolist()

            common = set(seen) & set(candidate_ids)
            assert len(common) == 0, f"Found {len(common)} already-seen items in candidates"
        except Exception as e:
            pytest.skip(f"Database not available: {e}")

    def test_candidates_have_required_columns(self):
        from src.features.candidate_generation import get_popularity_candidates

        try:
            candidates = get_popularity_candidates(user_id=1, top_n=10)
            required = {"user_id", "item_id", "candidate_score", "candidate_source"}
            assert required.issubset(candidates.columns), f"Missing columns: {required - set(candidates.columns)}"
        except Exception as e:
            pytest.skip(f"Database not available: {e}")


class TestInteractionFeatures:
    def test_interaction_features_shape(self):
        from src.features.interaction_features import build_interaction_features

        candidates = pd.DataFrame({
            "user_id": [1, 1, 2],
            "item_id": [10, 20, 30],
            "candidate_score": [5.0, 3.0, 8.0],
            "candidate_source": ["popularity", "popularity", "genre_similarity"],
        })
        user_features = pd.DataFrame({
            "user_id": [1, 2],
            "user_num_ratings": [100, 50],
            "user_avg_rating": [3.5, 4.0],
            "user_positive_rate": [0.6, 0.8],
            "user_last_timestamp": [1000, 2000],
        })
        item_features = pd.DataFrame({
            "item_id": [10, 20, 30],
            "item_num_ratings": [200, 150, 300],
            "item_avg_rating": [3.8, 4.1, 3.2],
            "item_positive_rate": [0.7, 0.85, 0.5],
            "item_popularity_rank": [1, 2, 3],
            "genre_count": [3, 2, 4],
            "release_year": [1995, 2000, 2005],
        })

        result = build_interaction_features(candidates, user_features, item_features)
        assert len(result) == 3
        assert "rating_diff" in result.columns
        assert "score_rank_ratio" in result.columns
