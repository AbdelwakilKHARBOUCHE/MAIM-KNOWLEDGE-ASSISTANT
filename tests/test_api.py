
import pytest
from fastapi.testclient import TestClient

from app.api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"
    assert data["message"] == "MAIM Knowledge Assistant API"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["pipeline_initialized"] is True


def test_chat_endpoint(client):
    response = client.post(
        "/api/v1/chat",
        json={
            "question": (
                "Quels sont les sujets introduits "
                "dans le premier cours ?"
            ),
            "language": "French"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["data"]["answer"]
    assert isinstance(data["data"]["sources"], list)


def test_empty_question(client):
    response = client.post(
        "/api/v1/chat",
        json={
            "question": "",
            "language": "French"
        }
    )

    assert response.status_code == 422


def test_question_too_long(client):
    response = client.post(
        "/api/v1/chat",
        json={
            "question": "A" * 2001,
            "language": "French"
        }
    )

    assert response.status_code == 422


def test_missing_question(client):
    response = client.post(
        "/api/v1/chat",
        json={
            "language": "French"
        }
    )

    assert response.status_code == 422
