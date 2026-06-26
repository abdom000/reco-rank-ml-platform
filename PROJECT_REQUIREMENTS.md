# RecoRank ML Platform - Project Requirements

## Overview
Build an end-to-end recommendation and ranking ML system using Python, SQL, PostgreSQL, MLflow, FastAPI, Docker, and ranking metrics. The system must demonstrate applied ML, recommendation systems, ranking, SQL feature engineering, experiment tracking, model serving, Docker, testing, and documentation.

## Core Requirements
1. Load MovieLens data
2. Store users, movies, and ratings in PostgreSQL
3. Build user, item, and interaction features using SQL and Python
4. Train baseline recommendation models
5. Train a ranking model using LightGBM or CatBoost
6. Evaluate models with classification and ranking metrics
7. Track experiments with MLflow
8. Save the best model artifact
9. Serve recommendations using FastAPI
10. Log API prediction requests into PostgreSQL
11. Run with Docker Compose
12. Include tests and clean documentation

## Tech Stack
Python 3.11+, PostgreSQL, SQL, Pandas, NumPy, scikit-learn, CatBoost, MLflow, FastAPI, SQLAlchemy, Pydantic, Docker, Docker Compose, pytest

## Completion Criteria
- [x] docker compose up --build works
- [x] PostgreSQL starts
- [x] MLflow starts
- [x] FastAPI starts
- [x] Data loads into PostgreSQL
- [x] Features are built
- [x] At least 3 models are trained
- [x] MLflow logs experiments
- [x] Best model artifact is saved
- [x] /health works
- [x] /recommend works
- [x] /rank works
- [x] Prediction logs are saved
- [x] Ranking metrics are calculated
- [x] Results table exists
- [x] Tests pass
- [x] README is complete
- [x] Docs are complete

## Stretch Goals
- [ ] Optuna tuning
- [ ] Redis cache
- [ ] Streamlit dashboard
- [ ] RAG assistant
