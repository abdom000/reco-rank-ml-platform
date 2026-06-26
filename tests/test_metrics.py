import pytest
import numpy as np
from src.evaluation.ranking_metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    hit_rate_at_k,
    coverage_at_k,
    compute_ranking_metrics,
)


class TestPrecisionAtK:
    def test_perfect_precision(self):
        y_true = [1, 2, 3]
        y_pred = [1, 2, 3, 4, 5]
        assert precision_at_k(y_true, y_pred, 3) == 1.0

    def test_no_relevant(self):
        y_true = [4, 5]
        y_pred = [1, 2, 3]
        assert precision_at_k(y_true, y_pred, 3) == 0.0

    def test_partial_precision(self):
        y_true = [1, 3]
        y_pred = [1, 2, 3, 4]
        assert precision_at_k(y_true, y_pred, 4) == 0.5

    def test_k_zero(self):
        assert precision_at_k([1], [], 0) == 0.0


class TestRecallAtK:
    def test_full_recall(self):
        y_true = [1, 2]
        y_pred = [1, 2, 3]
        assert recall_at_k(y_true, y_pred, 3) == 1.0

    def test_no_recall(self):
        y_true = [4, 5]
        y_pred = [1, 2, 3]
        assert recall_at_k(y_true, y_pred, 3) == 0.0

    def test_partial_recall(self):
        y_true = [1, 2, 3]
        y_pred = [1, 4, 5]
        assert recall_at_k(y_true, y_pred, 3) == pytest.approx(1.0 / 3.0)


class TestNDCGAtK:
    def test_perfect_ndcg(self):
        y_true = [1, 2, 3]
        y_pred = [1, 2, 3]
        assert ndcg_at_k(y_true, y_pred, 3) == pytest.approx(1.0)

    def test_imperfect_ndcg(self):
        y_true = [1, 2]
        y_pred = [1, 3, 2]
        ndcg = ndcg_at_k(y_true, y_pred, 3)
        assert 0 < ndcg < 1.0


class TestMAPAtK:
    def test_perfect_map(self):
        y_true = [1, 2]
        y_pred = [1, 2, 3]
        assert map_at_k(y_true, y_pred, 3) == pytest.approx(1.0)

    def test_zero_map(self):
        assert map_at_k([], [1, 2], 2) == 0.0


class TestHitRateAtK:
    def test_hit(self):
        assert hit_rate_at_k([1, 2], [3, 1, 4], 3) == 1.0

    def test_no_hit(self):
        assert hit_rate_at_k([4, 5], [1, 2, 3], 3) == 0.0


class TestCoverageAtK:
    def test_full_coverage(self):
        all_preds = [[1, 2], [3, 4]]
        assert coverage_at_k(all_preds, 4, 2) == 1.0

    def test_partial_coverage(self):
        all_preds = [[1, 2], [1, 2]]
        assert coverage_at_k(all_preds, 4, 2) == 0.5

    def test_zero_items(self):
        assert coverage_at_k([], 0, 2) == 0.0


class TestComputeRankingMetrics:
    def test_returns_all_metrics(self):
        y_true_list = [[1, 2], [3, 4]]
        y_pred_list = [[1, 2, 3], [3, 4, 5]]
        results = compute_ranking_metrics(y_true_list, y_pred_list, k_values=[5, 10])
        assert "Precision@5" in results
        assert "Recall@5" in results
        assert "NDCG@5" in results
        assert "MAP@5" in results
        assert "HitRate@5" in results

    def test_metrics_in_range(self):
        y_true_list = [[1, 2], [3, 4]]
        y_pred_list = [[1, 2, 3], [3, 4, 5]]
        results = compute_ranking_metrics(y_true_list, y_pred_list, k_values=[5])
        for v in results.values():
            assert 0 <= v <= 1
