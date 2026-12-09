import json
import re

from google import genai
from google.genai import types

from backend.config import (
    LLM_PROVIDER,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_TIMEOUT,
)

from backend.agents.ollama_agent import ollama_agent


# ============================================================
# GEMINI AGENT
# ============================================================

class GeminiAgent:

    def __init__(self):

        self.api_key = GEMINI_API_KEY
        self.model = GEMINI_MODEL

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing from .env."
            )

    async def generate_response(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        response_format=None,
    ) -> str:

        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_prompt or None,
        )

        if response_format is not None:
            config.response_mime_type = "application/json"

        try:

            http_options = types.HttpOptions(
                timeout=GEMINI_TIMEOUT * 1000,
            )

            async with genai.Client(
                api_key=self.api_key,
                http_options=http_options,
            ).aio as client:

                response = await client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )

            result = response.text

            if not result:
                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            return result.strip()

        except Exception as exc:

            raise RuntimeError(
                f"Gemini API request failed: {exc}"
            ) from exc

    @staticmethod
    def extract_json(response: str) -> dict:

        response = response.strip()

        # Remove Markdown JSON fences if present.

        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE,
        ).strip()

        try:

            result = json.loads(response)

            if isinstance(result, dict):
                return result

        except json.JSONDecodeError:
            pass

        match = re.search(
            r"\{.*\}",
            response,
            re.DOTALL,
        )

        if match:

            try:

                result = json.loads(match.group())

                if isinstance(result, dict):
                    return result

            except json.JSONDecodeError:
                pass

        raise ValueError(
            "Gemini did not return valid JSON."
        )

    async def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
    ) -> dict:

        last_error = None

        for attempt in range(2):

            try:

                response = await self.generate_response(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=0.0,
                    response_format="json",
                )

                return self.extract_json(response)

            except ValueError as exc:

                last_error = exc

                if attempt == 0:

                    prompt += """

IMPORTANT:
Your previous response was not valid JSON.

Return ONLY one valid JSON object.
Do not include Markdown or explanations outside JSON.
"""

        raise ValueError(
            "Gemini failed to generate valid JSON after retry."
        ) from last_error


# ============================================================
# COMMON LLM PROVIDER
# ============================================================

class LLMProvider:

    def __init__(self):

        self.provider_name = LLM_PROVIDER

        if self.provider_name == "gemini":

            self.agent = GeminiAgent()

        elif self.provider_name == "ollama":

            self.agent = ollama_agent

        else:

            raise ValueError(
                f"Unsupported LLM provider: {self.provider_name}. "
                "Supported providers: gemini, ollama."
            )

        print(
            f"ResearchX: LLM provider initialized: "
            f"{self.provider_name}",
            flush=True,
        )

    async def generate_response(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        response_format=None,
    ) -> str:

        return await self.agent.generate_response(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            response_format=response_format,
        )

    async def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
    ) -> dict:

        return await self.agent.generate_json(
            prompt=prompt,
            system_prompt=system_prompt,
        )


# ============================================================
# GLOBAL LLM PROVIDER INSTANCE
# ============================================================

llm_provider = LLMProvider()