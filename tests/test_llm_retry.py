"""Unit tests for GeminiLLMProvider exponential backoff retry logic."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import errors
from pydantic import BaseModel

from app.config import GeminiLLMProvider
from app.exceptions import LLMServiceError


class SampleSchema(BaseModel):
    answer: str


def test_generate_text_retries_with_exponential_backoff_on_503_and_429() -> None:
    attempts = 0
    sleep_calls: list[float] = []

    class FlakyModels:
        def generate_content(self, **_kwargs):
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise errors.ServerError(503, {"message": "Service Unavailable", "status": "UNAVAILABLE"})
            if attempts <= 5:
                raise errors.ClientError(429, {"message": "Rate limit exceeded", "status": "RESOURCE_EXHAUSTED"})
            return SimpleNamespace(text="Recovered after retries")

    provider = GeminiLLMProvider(api_key="fake-key", model="gemini-3.8-flash", max_retries=5, base_backoff_sec=2.0)
    provider._client = SimpleNamespace(models=FlakyModels())

    with patch("app.config.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        result = provider.generate_text("hello")

    assert result == "Recovered after retries"
    assert attempts == 6
    assert sleep_calls == [2.0, 4.0, 8.0, 16.0, 32.0]


def test_generate_structured_retries_429_and_fails_fast_on_400() -> None:
    attempts = 0
    sleep_calls: list[float] = []

    class FlakyStructuredModels:
        def generate_content(self, **_kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise errors.ClientError(429, {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"})
            return SimpleNamespace(parsed=SampleSchema(answer="ok"), text='{"answer": "ok"}')

    provider = GeminiLLMProvider(api_key="fake-key", model="gemini-3.8-flash")
    provider._client = SimpleNamespace(models=FlakyStructuredModels())

    with patch("app.config.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        parsed = provider.generate_structured("prompt", SampleSchema)

    assert parsed.answer == "ok"
    assert sleep_calls == [2.0]

    # Non-retryable 400 error raises LLMServiceError immediately without sleeping
    bad_sleeps: list[float] = []

    class BadRequestModels:
        def generate_content(self, **_kwargs):
            raise errors.ClientError(400, {"message": "Invalid argument", "status": "INVALID_ARGUMENT"})

    provider._client = SimpleNamespace(models=BadRequestModels())
    with patch("app.config.time.sleep", side_effect=lambda s: bad_sleeps.append(s)):
        with pytest.raises(LLMServiceError, match="400"):
            provider.generate_structured("prompt", SampleSchema)

    assert bad_sleeps == []


def test_generate_text_raises_llm_service_error_when_retries_exhausted() -> None:
    sleep_calls: list[float] = []

    class Always503Models:
        def generate_content(self, **_kwargs):
            raise errors.ServerError(503, {"message": "Overloaded", "status": "UNAVAILABLE"})

    provider = GeminiLLMProvider(api_key="fake-key", model="gemini-3.8-flash", max_retries=5, base_backoff_sec=2.0)
    provider._client = SimpleNamespace(models=Always503Models())

    with patch("app.config.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        with pytest.raises(LLMServiceError, match="503"):
            provider.generate_text("hello")

    assert sleep_calls == [2.0, 4.0, 8.0, 16.0, 32.0]


def test_daily_quota_exhaustion_fails_fast_without_sleeping() -> None:
    sleep_calls: list[float] = []

    class DailyQuotaModels:
        def generate_content(self, **_kwargs):
            raise errors.ClientError(
                429,
                {
                    "message": "Embed content requests per day limit exceeded on Free Tier.",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "quotaId": "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier",
                        },
                        {"retryDelay": "51024s"},
                    ],
                },
            )

    provider = GeminiLLMProvider(api_key="fake-key", model="gemini-3.8-flash")
    provider._client = SimpleNamespace(models=DailyQuotaModels())

    with patch("app.config.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        with pytest.raises(LLMServiceError, match="per day"):
            provider.generate_text("hello")

    assert sleep_calls == []

