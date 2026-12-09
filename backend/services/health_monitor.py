import asyncio
import logging
import time

import httpx
from google import genai
from google.genai import types

from backend.config import (
    LLM_PROVIDER,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)

logger = logging.getLogger(__name__)

GEMINI_HEALTH_TIMEOUT = 8
OLLAMA_HEALTH_TIMEOUT = 4
MCP_HEALTH_TIMEOUT = 10


def make_result(status, **kwargs):
    return {
        "status": status,
        **kwargs,
    }


async def check_gemini():
    """Check Gemini model availability without generating content."""

    if not GEMINI_API_KEY:
        return make_result(
            "unhealthy",
            error="Gemini API key is not configured.",
        )

    started = time.perf_counter()

    try:
        http_options = types.HttpOptions(
            timeout=GEMINI_HEALTH_TIMEOUT * 1000,
        )

        async with genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=http_options,
        ).aio as client:

            model = await asyncio.wait_for(
                client.models.get(model=GEMINI_MODEL),
                timeout=GEMINI_HEALTH_TIMEOUT,
            )

        if not model:
            raise RuntimeError("Gemini model metadata unavailable.")

        return make_result(
            "healthy",
            model=GEMINI_MODEL,
            latency_ms=round(
                (time.perf_counter() - started) * 1000,
                2,
            ),
        )

    except Exception as exc:
        logger.warning("Gemini health check failed: %s", exc)

        return make_result(
            "unhealthy",
            model=GEMINI_MODEL,
            error="Gemini is unavailable or the model check failed.",
        )


async def check_ollama():
    """Check Ollama availability and configured model without generation."""

    started = time.perf_counter()

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(OLLAMA_HEALTH_TIMEOUT),
        ) as client:

            response = await client.get(
                f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"
            )

            response.raise_for_status()

            payload = response.json()

        models = payload.get("models", [])

        available_models = {
            item.get("name")
            for item in models
            if isinstance(item, dict)
        }

        if OLLAMA_MODEL not in available_models:
            return make_result(
                "unhealthy",
                model=OLLAMA_MODEL,
                error="Configured Ollama model is not installed.",
            )

        return make_result(
            "healthy",
            model=OLLAMA_MODEL,
            latency_ms=round(
                (time.perf_counter() - started) * 1000,
                2,
            ),
        )

    except Exception as exc:
        logger.warning("Ollama health check failed: %s", exc)

        return make_result(
            "unhealthy",
            model=OLLAMA_MODEL,
            error="Ollama is unavailable or its model check failed.",
        )


async def check_mcp():
    """Start MCP temporarily, verify registered tools, and close it."""

    from backend.services.mcp_client import ResearchMCPClient

    started = time.perf_counter()
    client = ResearchMCPClient()

    try:
        async def inspect_server():
            await client.connect()
            tools = await client.list_tools()

            tool_names = {
                tool.name
                for tool in tools
            }

            required_tools = {
                "search_web",
                "fetch_webpage",
            }

            missing_tools = required_tools - tool_names

            if missing_tools:
                raise RuntimeError(
                    "Required MCP tools are missing."
                )

            return sorted(tool_names)

        tool_names = await asyncio.wait_for(
            inspect_server(),
            timeout=MCP_HEALTH_TIMEOUT,
        )

        return make_result(
            "healthy",
            tools=tool_names,
            latency_ms=round(
                (time.perf_counter() - started) * 1000,
                2,
            ),
        )

    except Exception as exc:
        logger.warning("MCP health check failed: %s", exc)

        return make_result(
            "unhealthy",
            error="MCP server is unavailable or failed initialization.",
        )

    finally:
        try:
            await asyncio.wait_for(
                client.close(),
                timeout=3,
            )
        except Exception as exc:
            logger.warning("MCP cleanup failed: %s", exc)


async def check_dependencies():
    """Check the active LLM provider and MCP server."""

    provider = LLM_PROVIDER.strip().lower()

    if provider == "gemini":
        llm_check = check_gemini()
    elif provider == "ollama":
        llm_check = check_ollama()
    else:
        llm_check = None

    checks = {
        "api": make_result("healthy"),
        "llm_provider": make_result(
            "unhealthy",
            error="Unsupported LLM provider configuration.",
        ),
    }

    if llm_check is not None:
        llm_result, mcp_result = await asyncio.gather(
            llm_check,
            check_mcp(),
        )

        checks["llm_provider"] = llm_result
        checks["mcp"] = mcp_result

    else:
        mcp_result = await check_mcp()
        checks["mcp"] = mcp_result

    dependency_statuses = [
        checks["llm_provider"]["status"],
        checks["mcp"]["status"],
    ]

    if all(status == "healthy" for status in dependency_statuses):
        overall_status = "healthy"
    else:
        overall_status = "degraded"

    return {
        "application": "ResearchX",
        "status": overall_status,
        "dependencies": checks,
    }
