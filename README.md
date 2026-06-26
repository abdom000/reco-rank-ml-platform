# RecoRank ML Platform

End-to-end recommendation and ranking ML system built with Python, SQL, PostgreSQL, scikit-learn/CatBoost, MLflow, FastAPI, and Docker.

This project demonstrates SQL feature engineering, candidate generation, ranking models, experiment tracking, model serving, and top-K recommendation evaluation.

## Problem Statement

Build a two-stage recommendation system that:
1. Generates candidate items for each user (popularity + genre similarity)
2. Ranks candidates using a trained ML model
3. Serves recommendations via a REST API
4. Tracks experiments with MLflow
5. Logs all predictions to PostgreSQL

## Dataset

**MovieLens 100K** from GroupLens Research:
- 100,000 ratings (1-5)
- 943 users
- 1,682 movies
- Each user has rated at least 20 movies
- **Target**: `is_positive = 1 if rating >= 4 else 0`

## Architecture

```
Raw MovieLens Data  →  PostgreSQL  →  SQL Feature Extraction
        ↓
Training Dataset  →  Candidate Generation  →  Ranking Model
        ↓
MLflow Tracking  →  Model Artifact  →  FastAPI Service
        ↓
Prediction Logs in PostgreSQL
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Database | PostgreSQL 16 |
| ML | scikit-learn, CatBoost |
| Experiment tracking | MLflow |
| API | FastAPI + Uvicorn |
| Containerization | Docker + Docker Compose |
| Testing | pytest |
| Features | SQL (CTE, window functions, GROUP BY, JOIN) |

## How to Run Locally

### Prerequisites
- Python 3.11+
- PostgreSQL (optional, can use Docker)
- Docker & Docker Compose (for containerized run)

### 1. Setup

```bash
make setup
```

### 2. Start Docker services

```bash
make docker-up
```

### 3. Download data

```bash
make download-data
```

### 4. Load data into PostgreSQL

```bash
make load-data
```

### 5. Build features

```bash
make build-features
```

### 6. Train models

```bash
make train
```

### 7. Evaluate

```bash
make evaluate
```

### 8. Serve API

```bash
make serve
```

### 9. Run tests

```bash
make test
```

## How to Run with Docker

```bash
# Build and start all services
docker compose up --build

# Or use make:
make docker-up
```

After starting:
- FastAPI docs: http://localhost:8000/docs
- MLflow UI: http://localhost:5001

## ML Pipeline

### Stage 1: Candidate Generation
- **Popularity baseline**: Top-N most rated items not seen by user
- **Genre similarity**: Items sharing genres with user's highly-rated movies

### Stage 2: Ranking
- Features: user stats, item stats, interaction features
- Models compared: LogisticRegression, HistGradientBoost, CatBoost
- Time-based train/val/test split (70/15/15)

## SQL Feature Extraction

All feature engineering starts in SQL:
- `sql/002_user_features.sql` - User-level aggregates (COUNT, AVG, CASE WHEN)
- `sql/003_item_features.sql` - Item-level aggregates with window functions (ROW_NUMBER)
- `sql/004_training_dataset.sql` - Full feature join with time-based split (CTE, PERCENTILE_CONT)

This demonstrates:
- JOIN, GROUP BY, CASE WHEN
- Window functions
- Common Table Expressions (CTEs)
- Aggregate functions (COUNT, AVG, MAX)
- Time-based percentile split

## Models Compared

| Model | Type | Description |
|-------|------|-------------|
| PopularityBaseline | Heuristic | Recommend most popular unseen items |
| ItemBasedCF | Collaborative | Cosine similarity on user-item matrix |
| LogisticRegression | Linear | Simple interpretable classifier |
| HistGradientBoost | Tree ensemble | Gradient boosting (scikit-learn) |
| CatBoost | Tree ensemble | Gradient boosting with categorical support |

## Evaluation Metrics

### Classification Metrics
- ROC-AUC, Log Loss, F1, Precision, Recall, Accuracy

### Ranking Metrics (K = 5, 10, 20)
- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **NDCG@K**: Discounted cumulative gain (position-aware)
- **MAP@K**: Mean average precision across users
- **HitRate@K**: Whether at least one relevant item is recommended

## Results

| Model | ROC-AUC | Log Loss | F1 | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | HitRate@10 |
|-------|---------|----------|----|--------------|-----------|--------|---------|------------|
| CatBoostRanker_Tuned | 0.7818 | 0.5534 | 0.7653 | 0.3221 | 0.0840 | 0.2103 | 0.3187 | 0.7920 |

The tuned CatBoost ranker achieved ROC-AUC 0.7818 and F1 0.7653 on the time-based test split, showing reasonable separation between positive and negative user-item interactions. Precision@10 reached 0.3221, while HitRate@10 reached 0.7920, meaning most users received at least one relevant movie in the top 10 recommendations. Recall@10 is lower because each user may have multiple relevant test interactions, and only 10 items are recommended.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/model-info` | Model metadata |
| POST | `/recommend` | Get top-K recommendations |
| POST | `/rank` | Rank candidate items |

### API Examples

```bash
# Health
curl http://localhost:8000/health

# Recommend
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "top_k": 5}'

# Rank
curl -X POST http://localhost:8000/rank \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "candidate_item_ids": [1, 2, 3, 4, 5]}'
```

## MLflow Tracking

MLflow runs at http://localhost:5000 with experiments:
- `popularity_baseline`
- `logistic_regression_ranker`
- `hist_gradient_boosting_ranker`
- `catboost_ranker`
- `tuned_best_ranker`

Each experiment logs: model parameters, classification/ranking metrics, training time.

## Limitations

1. **Cold-start**: New users/items with no history cannot be recommended
2. **Popularity bias**: Model may favor popular items
3. **Static model**: No continuous learning from new interactions
4. **Small dataset**: MovieLens 100K is relatively small
5. **No user context**: Time, device, location not considered

## Future Improvements

1. [ ] Optuna hyperparameter tuning
2. [ ] Redis caching for popular requests
3. [ ] Streamlit dashboard
4. [ ] RAG assistant for project Q&A
5. [ ] MovieLens 1M support
6. [ ] Matrix factorization (SVD, NMF)
7. [ ] A/B testing framework
8. [ ] SHAP model explanations
9. [ ] Continuous model retraining pipeline
