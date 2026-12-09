import json
import re

import httpx

from backend.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
)


class OllamaAgent:

    def __init__(self):

        self.base_url = OLLAMA_BASE_URL
        self.model = OLLAMA_MODEL
        self.timeout = OLLAMA_TIMEOUT

        # Keep the model loaded for 10 minutes.
        self.keep_alive = "10m"

    async def generate_response(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        response_format=None,
    ) -> str:

        url = f"{self.base_url}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,

            # Model retention configuration.
            "keep_alive": self.keep_alive,

            "options": {
                "temperature": temperature,
            },
        }

        if response_format is not None:
            payload["format"] = response_format

        try:

            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                response = await client.post(
                    url,
                    json=payload,
                )

                response.raise_for_status()

                result = response.json()

                # ==================================
                # OLLAMA PERFORMANCE MONITORING
                # ==================================

                def to_seconds(value):

                    if not isinstance(value, (int, float)):
                        return 0

                    return round(
                        value / 1_000_000_000,
                        2,
                    )

                load_time = to_seconds(
                    result.get("load_duration", 0)
                )

                prompt_time = to_seconds(
                    result.get("prompt_eval_duration", 0)
                )

                generation_time = to_seconds(
                    result.get("eval_duration", 0)
                )

                total_time = to_seconds(
                    result.get("total_duration", 0)
                )

                prompt_tokens = result.get(
                    "prompt_eval_count",
                    0,
                )

                generated_tokens = result.get(
                    "eval_count",
                    0,
                )

                print(
                    "\nResearchX: Ollama Performance",
                    flush=True,
                )

                print(
                    f"Model: {self.model}",
                    flush=True,
                )

                print(
                    f"Model loading: {load_time}s",
                    flush=True,
                )

                print(
                    f"Prompt processing: {prompt_time}s "
                    f"({prompt_tokens} tokens)",
                    flush=True,
                )

                print(
                    f"Text generation: {generation_time}s "
                    f"({generated_tokens} tokens)",
                    flush=True,
                )

                print(
                    f"Total Ollama time: {total_time}s",
                    flush=True,
                )

                return result.get(
                    "response",
                    "",
                ).strip()

        except httpx.TimeoutException as exc:

            raise RuntimeError(
                "Ollama request timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:

            raise RuntimeError(
                f"Ollama returned HTTP "
                f"{exc.response.status_code}."
            ) from exc

        except httpx.RequestError as exc:

            raise RuntimeError(
                "Unable to connect to Ollama. "
                "Check whether Ollama is running."
            ) from exc

    @staticmethod
    def extract_json(response: str) -> dict:

        response = response.strip()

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
            "Ollama did not return valid JSON."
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
            "Ollama failed to generate valid JSON after retry."
        ) from last_error


ollama_agent = OllamaAgent()
