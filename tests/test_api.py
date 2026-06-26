import pytest
from fastapi.testclient import TestClient
from src.api.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "model_version" in data


def test_model_info_endpoint(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert "model_version" in data
    assert "trained_at" in data
    assert "metrics" in data


def test_recommend_endpoint_schema(client):
    response = client.post("/recommend", json={"user_id": 1, "top_k": 10})
    assert response.status_code in [200, 503]


def test_rank_endpoint_schema(client):
    response = client.post("/rank", json={"user_id": 1, "candidate_item_ids": [1, 2, 3]})
    assert response.status_code in [200, 503]


def test_recommend_invalid_user_id(client):
    response = client.post("/recommend", json={"user_id": -1, "top_k": 10})
    assert response.status_code == 422


def test_recommend_invalid_top_k(client):
    response = client.post("/recommend", json={"user_id": 1, "top_k": 0})
    assert response.status_code == 422
