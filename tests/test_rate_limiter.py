import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import rate_limiter


@pytest.fixture(autouse=True)
def reset_limiter():
    rate_limiter.research_rate_limiter.clear()
    yield
    rate_limiter.research_rate_limiter.clear()


def test_allows_requests_within_limit():

    limiter = rate_limiter.InMemoryRateLimiter(
        limit=2,
        window_seconds=60,
    )

    allowed, remaining, reset = limiter.check("127.0.0.1")

    assert allowed is True
    assert remaining == 1

    allowed, remaining, reset = limiter.check("127.0.0.1")

    assert allowed is True
    assert remaining == 0


def test_blocks_requests_after_limit():

    limiter = rate_limiter.InMemoryRateLimiter(
        limit=2,
        window_seconds=60,
    )

    limiter.check("127.0.0.1")
    limiter.check("127.0.0.1")

    allowed, remaining, reset = limiter.check("127.0.0.1")

    assert allowed is False
    assert remaining == 0
    assert reset > 0


def test_resets_after_window(monkeypatch):

    clock = [100.0]

    class FakeTime:
        @staticmethod
        def monotonic():
            return clock[0]

    monkeypatch.setattr(rate_limiter, "time", FakeTime)

    limiter = rate_limiter.InMemoryRateLimiter(
        limit=1,
        window_seconds=60,
    )

    assert limiter.check("127.0.0.1")[0] is True
    assert limiter.check("127.0.0.1")[0] is False

    clock[0] = 161.0

    assert limiter.check("127.0.0.1")[0] is True


def test_tracks_different_ips_independently():

    limiter = rate_limiter.InMemoryRateLimiter(
        limit=1,
        window_seconds=60,
    )

    assert limiter.check("192.168.1.1")[0] is True
    assert limiter.check("192.168.1.1")[0] is False

    assert limiter.check("192.168.1.2")[0] is True


def test_rejects_invalid_limit():

    with pytest.raises(ValueError):
        rate_limiter.InMemoryRateLimiter(
            limit=0,
            window_seconds=60,
        )


def test_rejects_invalid_window():

    with pytest.raises(ValueError):
        rate_limiter.InMemoryRateLimiter(
            limit=5,
            window_seconds=0,
        )


def test_api_returns_rate_limit_headers(monkeypatch):

    async def fake_research(topic):
        return {"topic": topic, "status": "success"}

    monkeypatch.setattr(
        "backend.main.run_research",
        fake_research,
    )

    client = TestClient(app)

    response = client.post(
        "/api/research",
        json={"topic": "Artificial intelligence research"},
    )

    assert response.status_code == 200
    assert response.headers["X-RateLimit-Limit"] == str(
        rate_limiter.research_rate_limiter.limit
    )
    assert response.headers["X-RateLimit-Remaining"] == str(
        rate_limiter.research_rate_limiter.limit - 1
    )


def test_api_blocks_excess_requests(monkeypatch):

    async def fake_research(topic):
        return {"topic": topic, "status": "success"}

    monkeypatch.setattr(
        "backend.main.run_research",
        fake_research,
    )

    monkeypatch.setattr(
        rate_limiter.research_rate_limiter,
        "limit",
        1,
    )

    client = TestClient(app)

    first_response = client.post(
        "/api/research",
        json={"topic": "Artificial intelligence research"},
    )

    second_response = client.post(
        "/api/research",
        json={"topic": "Artificial intelligence research"},
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 429

    assert second_response.json()["detail"] == (
        "Too many research requests. Please try again later."
    )

    assert second_response.headers["Retry-After"]
    assert second_response.headers["X-RateLimit-Limit"] == "1"
    assert second_response.headers["X-RateLimit-Remaining"] == "0"

def test_expired_entries_are_cleaned_up(monkeypatch):

    clock = [100.0]

    class FakeTime:

        @staticmethod
        def monotonic():
            return clock[0]

    monkeypatch.setattr(rate_limiter, "time", FakeTime)

    limiter = rate_limiter.InMemoryRateLimiter(
        limit=2,
        window_seconds=60,
    )

    limiter.check("192.168.1.10")

    assert "192.168.1.10" in limiter.requests

    clock[0] = 161.0

    limiter.check("192.168.1.20")

    assert "192.168.1.10" not in limiter.requests
    assert "192.168.1.20" in limiter.requests
