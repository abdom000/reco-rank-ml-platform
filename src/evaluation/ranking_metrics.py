import numpy as np


K_VALUES = [5, 10, 20]


def precision_at_k(y_true: list, y_pred: list, k: int) -> float:
    top_k = y_pred[:k]
    relevant = sum(1 for item in top_k if item in y_true)
    return relevant / k if k > 0 else 0.0


def recall_at_k(y_true: list, y_pred: list, k: int) -> float:
    top_k = y_pred[:k]
    relevant = sum(1 for item in top_k if item in y_true)
    return relevant / len(y_true) if len(y_true) > 0 else 0.0


def ndcg_at_k(y_true: list, y_pred: list, k: int) -> float:
    top_k = y_pred[:k]
    dcg = 0.0
    for i, item in enumerate(top_k):
        if item in y_true:
            dcg += 1.0 / np.log2(i + 2)
    ideal = min(len(y_true), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def map_at_k(y_true: list, y_pred: list, k: int) -> float:
    top_k = y_pred[:k]
    relevant_count = 0
    sum_precisions = 0.0
    for i, item in enumerate(top_k):
        if item in y_true:
            relevant_count += 1
            sum_precisions += relevant_count / (i + 1)
    return sum_precisions / min(len(y_true), k) if len(y_true) > 0 else 0.0


def hit_rate_at_k(y_true: list, y_pred: list, k: int) -> float:
    top_k = y_pred[:k]
    return 1.0 if any(item in y_true for item in top_k) else 0.0


def coverage_at_k(all_predictions: list, total_items: int, k: int) -> float:
    recommended = set()
    for preds in all_predictions:
        recommended.update(preds[:k])
    return len(recommended) / total_items if total_items > 0 else 0.0


def compute_ranking_metrics(
    y_true_list: list,
    y_pred_list: list,
    k_values: list = None,
) -> dict:
    if k_values is None:
        k_values = K_VALUES
    results = {}
    for k in k_values:
        precisions = [precision_at_k(t, p, k) for t, p in zip(y_true_list, y_pred_list)]
        recalls = [recall_at_k(t, p, k) for t, p in zip(y_true_list, y_pred_list)]
        ndcgs = [ndcg_at_k(t, p, k) for t, p in zip(y_true_list, y_pred_list)]
        maps = [map_at_k(t, p, k) for t, p in zip(y_true_list, y_pred_list)]
        hit_rates = [hit_rate_at_k(t, p, k) for t, p in zip(y_true_list, y_pred_list)]
        results[f"Precision@{k}"] = np.mean(precisions)
        results[f"Recall@{k}"] = np.mean(recalls)
        results[f"NDCG@{k}"] = np.mean(ndcgs)
        results[f"MAP@{k}"] = np.mean(maps)
        results[f"HitRate@{k}"] = np.mean(hit_rates)
    return results
