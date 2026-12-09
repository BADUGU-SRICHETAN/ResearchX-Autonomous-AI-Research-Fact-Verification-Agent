import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from backend.services import health_monitor as health


def run_async(coroutine):
    return asyncio.run(coroutine)


# ============================================================
# GEMINI TESTS
# ============================================================

def test_gemini_missing_api_key():

    with patch.object(health, "GEMINI_API_KEY", ""):

        result = run_async(health.check_gemini())

    assert result["status"] == "unhealthy"
    assert "not configured" in result["error"]


def test_gemini_health_check_success():

    fake_client = MagicMock()

    fake_client.aio = fake_client
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    fake_client.models.get = AsyncMock(
        return_value=SimpleNamespace(name="test-model")
    )

    with patch.object(health, "GEMINI_API_KEY", "test-key"), \
         patch.object(health.genai, "Client", return_value=fake_client):

        result = run_async(health.check_gemini())

    assert result["status"] == "healthy"
    assert result["model"] == health.GEMINI_MODEL
    fake_client.models.get.assert_awaited_once()


# ============================================================
# OLLAMA TESTS
# ============================================================

def test_ollama_health_check_success():

    fake_response = MagicMock()
    fake_response.json.return_value = {
        "models": [
            {"name": health.OLLAMA_MODEL}
        ]
    }

    fake_client = MagicMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(return_value=fake_response)

    with patch.object(
        health.httpx,
        "AsyncClient",
        return_value=fake_client,
    ):

        result = run_async(health.check_ollama())

    assert result["status"] == "healthy"
    assert result["model"] == health.OLLAMA_MODEL

    fake_client.get.assert_awaited_once()


def test_ollama_missing_model():

    fake_response = MagicMock()
    fake_response.json.return_value = {
        "models": [
            {"name": "another-model"}
        ]
    }

    fake_client = MagicMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(return_value=fake_response)

    with patch.object(
        health.httpx,
        "AsyncClient",
        return_value=fake_client,
    ):

        result = run_async(health.check_ollama())

    assert result["status"] == "unhealthy"
    assert "not installed" in result["error"]


def test_ollama_connection_failure():

    fake_client = MagicMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    fake_client.get = AsyncMock(
        side_effect=ConnectionError("Ollama unavailable")
    )

    with patch.object(
        health.httpx,
        "AsyncClient",
        return_value=fake_client,
    ):

        result = run_async(health.check_ollama())

    assert result["status"] == "unhealthy"


# ============================================================
# MCP TESTS
# ============================================================

def test_mcp_health_check_success():

    fake_client = MagicMock()

    fake_client.connect = AsyncMock()
    fake_client.list_tools = AsyncMock(
        return_value=[
            SimpleNamespace(name="search_web"),
            SimpleNamespace(name="fetch_webpage"),
        ]
    )
    fake_client.close = AsyncMock()

    with patch(
        "backend.services.mcp_client.ResearchMCPClient",
        return_value=fake_client,
    ):

        result = run_async(health.check_mcp())

    assert result["status"] == "healthy"

    assert set(result["tools"]) == {
        "search_web",
        "fetch_webpage",
    }

    fake_client.connect.assert_awaited_once()
    fake_client.close.assert_awaited_once()


def test_mcp_missing_required_tool():

    fake_client = MagicMock()

    fake_client.connect = AsyncMock()
    fake_client.list_tools = AsyncMock(
        return_value=[
            SimpleNamespace(name="search_web")
        ]
    )
    fake_client.close = AsyncMock()

    with patch(
        "backend.services.mcp_client.ResearchMCPClient",
        return_value=fake_client,
    ):

        result = run_async(health.check_mcp())

    assert result["status"] == "unhealthy"
    fake_client.close.assert_awaited_once()


# ============================================================
# OVERALL HEALTH TESTS
# ============================================================

def test_all_dependencies_healthy():

    with patch.object(
        health,
        "LLM_PROVIDER",
        "gemini",
    ), patch.object(
        health,
        "check_gemini",
        new_callable=AsyncMock,
        return_value={"status": "healthy"},
    ), patch.object(
        health,
        "check_mcp",
        new_callable=AsyncMock,
        return_value={"status": "healthy"},
    ):

        result = run_async(health.check_dependencies())

    assert result["status"] == "healthy"
    assert result["dependencies"]["api"]["status"] == "healthy"


def test_dependency_failure_returns_degraded():

    with patch.object(
        health,
        "LLM_PROVIDER",
        "gemini",
    ), patch.object(
        health,
        "check_gemini",
        new_callable=AsyncMock,
        return_value={"status": "unhealthy"},
    ), patch.object(
        health,
        "check_mcp",
        new_callable=AsyncMock,
        return_value={"status": "healthy"},
    ):

        result = run_async(health.check_dependencies())

    assert result["status"] == "degraded"
    assert result["dependencies"]["llm_provider"]["status"] == "unhealthy"


def test_unsupported_provider_returns_degraded():

    with patch.object(
        health,
        "LLM_PROVIDER",
        "unsupported",
    ), patch.object(
        health,
        "check_mcp",
        new_callable=AsyncMock,
        return_value={"status": "healthy"},
    ):

        result = run_async(health.check_dependencies())

    assert result["status"] == "degraded"
    assert result["dependencies"]["llm_provider"]["status"] == "unhealthy"
