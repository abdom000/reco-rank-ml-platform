# Architecture

## System Diagram

```
Raw MovieLens Data (ml-100k)
        ↓
  PostgreSQL Database
   (users, movies, ratings)
        ↓
  SQL Feature Extraction
   (user_features, item_features)
        ↓
  Training Dataset
   (joined with time-based split)
        ↓
  Candidate Generation
   (popularity + genre similarity)
        ↓
  Ranking Model
   (LogisticRegression / HGB / CatBoost)
        ↓
  MLflow Tracking + Model Artifact
        ↓
  FastAPI Inference Service
   (/health, /model-info, /recommend, /rank)
        ↓
  Prediction Logs in PostgreSQL
```

## Component Overview

### 1. Data Layer
- **MovieLens 100K dataset** stored in PostgreSQL
- Tables: `users`, `movies`, `ratings`, `user_features`, `item_features`, `prediction_logs`
- SQL scripts for table creation and feature extraction

### 2. Feature Engineering
- **SQL-based features**: User stats (num ratings, avg rating, positive rate), Item stats (num ratings, avg rating, popularity rank)
- **Python-based features**: Genre match, rating differences, interaction features

### 3. Candidate Generation
- **Popularity baseline**: Top-N most rated items not seen by user
- **Genre similarity**: Items sharing genres with user's highly-rated movies
- Combined and deduplicated for up to 100 candidates per user

### 4. Model Training
- **Baselines**: Popularity baseline, Item-based Collaborative Filtering
- **Rankers**: Logistic Regression, HistGradientBoosting, CatBoost
- **Time-based split**: 70% train, 15% validation, 15% test (temporal order)

### 5. Experiment Tracking
- **MLflow**: Tracks parameters, metrics, and model artifacts
- 5 experiments: popularity_baseline, logistic_regression_ranker, hist_gradient_boosting_ranker, catboost_ranker, tuned_best_ranker

### 6. Model Serving
- **FastAPI** with 4 endpoints: /health, /model-info, /recommend, /rank
- Loads best model artifact and serves predictions
- Logs every recommendation request to PostgreSQL

### 7. Infrastructure
- **Docker Compose**: postgres (16), mlflow, api services
- **Makefile**: Setup, data download, training, evaluation, testing commands
