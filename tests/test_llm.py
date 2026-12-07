import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

import agent.llm as llm
from kb.routes import Route


class _Response:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}
        self.is_error = status_code >= 400

    def json(self):
        return self._payload


def _success_response():
    return _Response(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "route": Route.PAPER_CARDBOARD.value,
                                        "source_url": "https://www.bonnorange.de/source",
                                        "explanation": "Use the paper collection.",
                                    }
                                )
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 7},
        },
    )


def _settings(attempts=3):
    return SimpleNamespace(
        gemini_api_key=SecretStr("unit-test-only-not-a-real-key"),
        gemini_model="gemini-test",
        gemini_max_attempts=attempts,
    )


def test_gemini_structured_response_is_grounded_and_usage_is_counted(monkeypatch):
    captured = {}

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, url, **kwargs):
            captured["url"] = url
            captured["kwargs"] = kwargs
            return _success_response()

    monkeypatch.setattr(llm, "get_settings", _settings)
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **_kwargs: Client())

    explanation, usage = asyncio.run(
        llm.generate_grounded_explanation(
            item="Altpapier",
            city="bonn",
            language="en",
            route=Route.PAPER_CARDBOARD,
            source_url="https://www.bonnorange.de/source",
            evidence="Official evidence excerpt.",
        )
    )
    assert explanation == "Use the paper collection."
    assert usage == {"prompt_tokens": 13, "completion_tokens": 7}
    request = captured["kwargs"]
    assert "x-goog-api-key" in request["headers"]
    assert "params" not in request
    schema = request["json"]["generationConfig"]["responseSchema"]
    assert schema["properties"]["route"]["enum"] == [Route.PAPER_CARDBOARD.value]


def test_gemini_rate_limit_uses_bounded_retry_and_succeeds(monkeypatch):
    calls = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, **_kwargs):
            calls.append(1)
            if len(calls) < 3:
                return _Response(429, headers={"Retry-After": "0"})
            return _success_response()

    async def no_wait(_delay):
        return None

    monkeypatch.setattr(llm, "get_settings", lambda: _settings(attempts=3))
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **_kwargs: Client())
    monkeypatch.setattr(llm.asyncio, "sleep", no_wait)
    explanation, usage = asyncio.run(
        llm.generate_grounded_explanation(
            item="Altpapier",
            city="bonn",
            language="en",
            route=Route.PAPER_CARDBOARD,
            source_url="https://www.bonnorange.de/source",
            evidence="Official evidence excerpt.",
        )
    )
    assert len(calls) == 3
    assert explanation == "Use the paper collection."
    assert usage["prompt_tokens"] == 13


@pytest.mark.parametrize(
    "result",
    [
        [],
        {
            "route": Route.PAPER_CARDBOARD.value,
            "source_url": "https://www.bonnorange.de/source",
            "explanation": "Use the paper collection.",
            "extra": "unsupported",
        },
        {
            "route": Route.PAPER_CARDBOARD.value,
            "source_url": "https://www.bonnorange.de/source",
            "explanation": "See https://example.com for disposal instructions.",
        },
    ],
)
def test_gemini_rejects_malformed_or_ungrounded_explanations(monkeypatch, result):
    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, **_kwargs):
            return _Response(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": json.dumps(result)}],
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
                },
            )

    monkeypatch.setattr(llm, "get_settings", _settings)
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **_kwargs: Client())
    with pytest.raises(llm.LLMError):
        asyncio.run(
            llm.generate_grounded_explanation(
                item="paper",
                city="bonn",
                language="en",
                route=Route.PAPER_CARDBOARD,
                source_url="https://www.bonnorange.de/source",
                evidence="Official evidence excerpt.",
            )
        )
