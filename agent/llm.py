from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from kb.routes import Route
from service.config import get_settings


class LLMError(RuntimeError):
    pass


class LLMRateLimitError(LLMError):
    pass


class GroundedExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: Route
    source_url: str
    explanation: str = Field(min_length=1, max_length=500)

    @field_validator("explanation")
    @classmethod
    def reject_empty_or_linked_explanations(cls, value: str) -> str:
        explanation = value.strip()
        if not explanation:
            raise ValueError("Explanation must not be blank.")
        if re.search(r"https?://", explanation, re.IGNORECASE):
            raise ValueError("Explanation must not introduce a URL.")
        return explanation


async def generate_grounded_explanation(
    *,
    item: str,
    city: str,
    language: str,
    route: Route,
    source_url: str,
    evidence: str,
) -> tuple[str, dict[str, int]]:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise LLMError("Gemini is enabled but GEMINI_API_KEY is not configured.")

    api_key = settings.gemini_api_key.get_secret_value()
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{quote(settings.gemini_model, safe='')}:generateContent"
    )
    request_body = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "Write a concise explanation in the requested language using only the "
                        "provided official evidence. The route and source URL are fixed facts: "
                        "do not change either, add disposal claims, or invent information. "
                        "Return JSON matching the requested schema."
                    )
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": json.dumps(
                            {
                                "item": item,
                                "city": city,
                                "language": language,
                                "route": route.value,
                                "source_url": source_url,
                                "official_evidence": evidence,
                            },
                            ensure_ascii=False,
                        )
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "route": {"type": "STRING", "enum": [route.value]},
                    "source_url": {"type": "STRING", "enum": [source_url]},
                    "explanation": {"type": "STRING"},
                },
                "required": ["route", "source_url", "explanation"],
            },
        },
    }

    last_error: Exception | None = None
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0)) as client:
        for attempt in range(settings.gemini_max_attempts):
            try:
                response = await client.post(
                    endpoint,
                    headers={"x-goog-api-key": api_key},
                    json=request_body,
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
                if attempt + 1 == settings.gemini_max_attempts:
                    break
                await asyncio.sleep(min(2**attempt + random.random(), 8))
                continue

            if response.status_code == 429:
                last_error = LLMRateLimitError("Gemini rate limit reached.")
                if attempt + 1 == settings.gemini_max_attempts:
                    raise last_error
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = min(max(float(retry_after), 0.0), 30.0) if retry_after else 2**attempt
                except ValueError:
                    delay = 2**attempt
                await asyncio.sleep(delay)
                continue
            if response.status_code in (500, 502, 503, 504):
                last_error = LLMError(f"Gemini temporarily unavailable (HTTP {response.status_code}).")
                if attempt + 1 == settings.gemini_max_attempts:
                    raise last_error
                await asyncio.sleep(min(2**attempt + random.random(), 8))
                continue
            if response.is_error:
                raise LLMError(f"Gemini request failed (HTTP {response.status_code}).")

            try:
                payload: Any = response.json()
                if not isinstance(payload, dict):
                    raise TypeError("Gemini response must be an object.")
                candidate = payload["candidates"][0]["content"]["parts"][0]["text"]
                if not isinstance(candidate, str):
                    raise TypeError("Gemini candidate text must be a string.")
                result = GroundedExplanation.model_validate(json.loads(candidate))
                usage_metadata = payload.get("usageMetadata", {})
                if not isinstance(usage_metadata, dict):
                    raise TypeError("Gemini usage metadata must be an object.")
                prompt_tokens = usage_metadata.get("promptTokenCount", 0)
                completion_tokens = usage_metadata.get("candidatesTokenCount", 0)
                if (
                    type(prompt_tokens) is not int
                    or prompt_tokens < 0
                    or type(completion_tokens) is not int
                    or completion_tokens < 0
                ):
                    raise ValueError("Gemini token counts must be non-negative integers.")
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
            except (
                KeyError,
                IndexError,
                TypeError,
                ValueError,
                ValidationError,
                json.JSONDecodeError,
            ) as exc:
                raise LLMError("Gemini returned an invalid structured response.") from exc

            if result.route != route or result.source_url != source_url:
                raise LLMError("Gemini response failed route/source grounding validation.")
            return result.explanation, usage

    raise LLMError("Gemini request failed after bounded retries.") from last_error

