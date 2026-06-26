# API Examples

## Health Check

```bash
curl -X GET http://localhost:8000/health
```

Response:
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "v1"
}
```

## Model Info

```bash
curl -X GET http://localhost:8000/model-info
```

Response:
```json
{
  "model_name": "CatBoostRanker",
  "model_version": "v1",
  "trained_at": "2026-01-15",
  "metrics": {
    "roc_auc": 0.78,
    "precision_at_10": 0.72,
    "ndcg_at_10": 0.65
  }
}
```

## Recommend

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "top_k": 5}'
```

Response:
```json
{
  "user_id": 1,
  "model_version": "v1",
  "recommendations": [
    {
      "item_id": 50,
      "title": "Star Wars (1977)",
      "score": 0.91,
      "reason": "popular item and genre match"
    },
    {
      "item_id": 100,
      "title": "Toy Story (1995)",
      "score": 0.87,
      "reason": "popular item and genre match"
    }
  ],
  "latency_ms": 24.5
}
```

## Rank

```bash
curl -X POST http://localhost:8000/rank \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "candidate_item_ids": [1, 2, 3, 4, 5]}'
```

Response:
```json
{
  "user_id": 1,
  "ranked_items": [
    {"item_id": 3, "score": 0.85},
    {"item_id": 1, "score": 0.72},
    {"item_id": 5, "score": 0.61},
    {"item_id": 2, "score": 0.45},
    {"item_id": 4, "score": 0.32}
  ],
  "latency_ms": 12.3
}
```
