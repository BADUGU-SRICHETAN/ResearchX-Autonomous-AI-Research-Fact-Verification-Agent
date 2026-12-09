import asyncio

from types import SimpleNamespace

from backend.agents import llm_provider as provider_module


def test_gemini_client_receives_configured_timeout(monkeypatch):

    captured = {}

    class FakeModels:

        async def generate_content(self, **kwargs):
            return SimpleNamespace(text="Test Gemini response")

    class FakeClient:

        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = FakeModels()

        @property
        def aio(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        provider_module.genai,
        "Client",
        FakeClient,
    )

    agent = provider_module.GeminiAgent()

    result = asyncio.run(
        agent.generate_response(
            prompt="Test prompt",
        )
    )

    assert result == "Test Gemini response"

    assert "http_options" in captured

    assert (
        captured["http_options"].timeout
        == provider_module.GEMINI_TIMEOUT * 1000
    )


def test_gemini_timeout_is_configured_in_milliseconds():

    options = provider_module.types.HttpOptions(
        timeout=provider_module.GEMINI_TIMEOUT * 1000,
    )

    assert options.timeout == 180000


def test_gemini_extracts_valid_json():

    result = provider_module.GeminiAgent.extract_json(
        '{"status": "success", "score": 0.95}'
    )

    assert result["status"] == "success"
    assert result["score"] == 0.95
