import asyncio

from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch

import pytest

from backend.services.rate_limiter import research_rate_limiter

from backend.main import app


client = TestClient(app)

@pytest.fixture(autouse=True)
def reset_rate_limiter():

    research_rate_limiter.clear()

    yield

    research_rate_limiter.clear()



def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():

    mock_health = {
        "application": "ResearchX",
        "status": "healthy",
        "dependencies": {
            "api": {"status": "healthy"},
            "llm_provider": {"status": "healthy"},
            "mcp": {"status": "healthy"},
        },
    }

    with patch(
        "backend.main.check_dependencies",
        new_callable=AsyncMock,
        return_value=mock_health,
    ):

        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["dependencies"]["mcp"]["status"] == "healthy"


def test_invalid_short_topic():

    response = client.post(
        "/api/research",
        json={"topic": "AI"}
    )

    assert response.status_code == 422


def test_empty_topic():

    response = client.post(
        "/api/research",
        json={"topic": ""}
    )

    assert response.status_code == 422


def test_topic_exceeds_maximum_length():

    response = client.post(
        "/api/research",
        json={"topic": "A" * 501}
    )

    assert response.status_code == 422


def test_valid_research_request():

    mock_result = {
        "topic": "Applications of AI in healthcare",
        "plan": {},
        "search_results": [],
        "sources": [],
        "claims": [],
        "verification_results": [],
        "report": "Test research report",
        "status": "completed",
        "errors": [],
    }

    with patch(
        "backend.main.run_research",
        new_callable=AsyncMock,
        return_value=mock_result,
    ) as mock_runner:

        response = client.post(
            "/api/research",
            json={
                "topic": "Applications of AI in healthcare"
            }
        )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["report"] == "Test research report"

    mock_runner.assert_awaited_once_with(
        "Applications of AI in healthcare"
    )


def test_research_workflow_failure():

    with patch(
        "backend.main.run_research",
        new_callable=AsyncMock,
        side_effect=RuntimeError("Test workflow failure"),
    ):

        response = client.post(
            "/api/research",
            json={
                "topic": "Applications of AI in healthcare"
            }
        )

    assert response.status_code == 500
    assert "Research workflow failed" in response.json()["detail"]

def test_internal_workflow_error_is_not_exposed():

    with patch(
        "backend.main.run_research",
        new_callable=AsyncMock,
        side_effect=RuntimeError(
            "SECRET_INTERNAL_DATABASE_PATH"
        ),
    ):

        response = client.post(
            "/api/research",
            json={
                "topic": "Applications of AI in healthcare"
            }
        )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Research workflow failed. Please try again later."
    )

    assert "SECRET_INTERNAL_DATABASE_PATH" not in response.text


def test_workflow_value_error_returns_internal_server_error():

    with patch(
        "backend.main.run_research",
        new_callable=AsyncMock,
        side_effect=ValueError("Internal workflow validation failure"),
    ):

        response = client.post(
            "/api/research",
            json={
                "topic": "Applications of AI in healthcare"
            }
        )

    assert response.status_code == 500

    assert "Internal workflow validation failure" not in response.text


# ==================================================
# REQUEST CORRELATION ID TESTS
# ==================================================

def test_request_generates_correlation_id():

    response = client.get("/")

    assert response.status_code == 200

    request_id = response.headers.get(
        "X-Request-ID"
    )

    assert request_id is not None

    import uuid

    parsed_id = uuid.UUID(request_id)

    assert str(parsed_id) == request_id


def test_request_preserves_valid_correlation_id():

    request_id = "researchx-test-12345"

    response = client.get(
        "/",
        headers={
            "X-Request-ID": request_id,
        },
    )

    assert response.status_code == 200

    assert response.headers["X-Request-ID"] == request_id


def test_request_replaces_invalid_correlation_id():

    invalid_request_id = "invalid request id with spaces"

    response = client.get(
        "/",
        headers={
            "X-Request-ID": invalid_request_id,
        },
    )

    assert response.status_code == 200

    generated_id = response.headers.get(
        "X-Request-ID"
    )

    assert generated_id is not None

    assert generated_id != invalid_request_id

    import uuid

    uuid.UUID(generated_id)


# ==================================================
# RESEARCH WORKFLOW TIMEOUT TESTS
# ==================================================

def test_research_workflow_timeout_returns_504(monkeypatch):

    async def slow_research(topic):
        await asyncio.sleep(1)

    monkeypatch.setattr(
        "backend.main.RESEARCH_WORKFLOW_TIMEOUT_SECONDS",
        0.01,
    )

    with patch(
        "backend.main.run_research",
        new_callable=AsyncMock,
        side_effect=slow_research,
    ):

        response = client.post(
            "/api/research",
            json={
                "topic": "Applications of AI in healthcare"
            },
        )

    assert response.status_code == 504

    assert response.json()["detail"] == (
        "Research workflow timed out. Please try again."
    )


def test_individual_operation_timeout_returns_500(monkeypatch):

    monkeypatch.setattr(
        "backend.main.RESEARCH_WORKFLOW_TIMEOUT_SECONDS",
        10,
    )

    with patch(
        "backend.main.run_research",
        new_callable=AsyncMock,
        side_effect=TimeoutError("Individual operation timeout"),
    ):

        response = client.post(
            "/api/research",
            json={
                "topic": "Applications of AI in healthcare"
            },
        )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Research workflow failed. Please try again later."
    )
