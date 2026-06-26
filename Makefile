.PHONY: setup download-data docker-up docker-down load-data build-features train evaluate serve test format clean

# Setup virtual environment and install dependencies
setup:
	python3 -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

# Download MovieLens dataset
download-data:
	python -m src.data.download_data

# Start Docker containers
docker-up:
	docker compose up --build -d

# Stop Docker containers
docker-down:
	docker compose down

# Load data into PostgreSQL
load-data:
	python -m src.data.load_to_postgres

# Build SQL and Python features
build-features:
	python -m src.features.user_features
	python -m src.features.item_features
	python -m src.features.interaction_features
	python -m src.data.build_dataset
	python -m src.features.candidate_generation

# Train all models and log to MLflow
train:
	python -m src.models.popularity
	python -m src.models.collaborative_filtering
	python -m src.models.train_ranker

# Evaluate best model
evaluate:
	python -m src.evaluation.evaluate_model

# Start FastAPI server
serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Run tests
test:
	pytest tests/ -v --tb=short

# Format code
format:
	black src/ tests/
	isort src/ tests/

# Clean artifacts and cache
clean:
	rm -rf __pycache__ .pytest_cache
	rm -rf src/__pycache__ tests/__pycache__
	rm -rf artifacts/models/* artifacts/metrics/* artifacts/plots/*
	rm -rf mlruns mlartifacts
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
