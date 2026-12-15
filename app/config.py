"""Application configuration and provider-agnostic LLM factory."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Protocol, TypeVar

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.exceptions import LLMServiceError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")


class Settings(BaseSettings):
    """Validated runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = Field(default="gemini")
    gemini_api_key: str = Field(default="")
    llm_model: str = Field(default="gemini-3.8-flash")
    embedding_model: str = Field(default="gemini-embedding-2")

    database_url: str = Field(default="sqlite:///./learnsphere.db")
    qdrant_path: str = Field(default="./qdrant_storage")
    qdrant_url: str | None = Field(default=None)
    qdrant_api_key: str | None = Field(default=None)
    qdrant_collection: str = Field(default="learnsphere_chunks")

    jwt_secret: str = Field(default="change-me-use-a-32-byte-secret-key")
    jwt_algorithm: str = Field(default="HS256")
    jwt_expire_minutes: int = Field(default=60, ge=1)

    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    cors_origins: list[str] = Field(
        default=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
        ]
    )


class LLMProvider(Protocol):
    """Provider-agnostic interface for text and structured JSON generation."""

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate a plain-text completion for the given prompt."""
        ...

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        """Generate and validate a response matching `response_schema`."""
        ...


_RETRY_IN_RE = re.compile(r"Please retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]", re.IGNORECASE)


def is_retryable_genai_error(exc: Exception) -> bool:
    """Return True for transient 5xx server errors and 429 rate-limit errors."""
    from google.genai import errors

    if isinstance(exc, errors.ServerError):
        return True
    if isinstance(exc, errors.APIError):
        return getattr(exc, "code", None) in {429, 500, 502, 503, 504}
    return False


def extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Parse server-suggested retry delay from Gemini 429 error details when present."""
    text = str(exc)
    match = _RETRY_IN_RE.search(text) or _RETRY_DELAY_RE.search(text)
    if not match:
        return None
    return min(65.0, float(match.group(1)) + 0.5)


def execute_genai_with_retry(
    action_name: str,
    fn: Callable[[], R],
    *,
    max_retries: int = 5,
    base_backoff_sec: float = 2.0,
) -> R:
    """Execute a Google GenAI SDK call with exponential backoff and retryDelay support."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if is_retryable_genai_error(exc) and attempt < max_retries:
                backoff = base_backoff_sec * (2**attempt)
                suggested = extract_retry_delay_seconds(exc)
                delay = max(backoff, suggested) if suggested is not None else backoff
                logger.warning(
                    "%s encountered retryable Gemini error (%s); retrying in %.1fs (attempt %d/%d).",
                    action_name,
                    exc,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
                continue
            raise LLMServiceError(f"{action_name} failed: {exc}") from exc
    raise LLMServiceError(f"{action_name} failed after retries.")


class GeminiLLMProvider:
    """Gemini implementation of `LLMProvider` using the `google-genai` SDK."""

    def __init__(
        self,
        api_key: str,
        model: str,
        max_retries: int = 5,
        base_backoff_sec: float = 2.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._max_retries = max(0, max_retries)
        self._base_backoff_sec = base_backoff_sec
        self._client = None

    def _get_client(self):
        if not self._api_key:
            raise LLMServiceError(
                "GEMINI_API_KEY is not configured. Set it in .env before invoking LLM generation."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _execute_with_retry(self, action_name: str, fn: Callable[[], R]) -> R:
        return execute_genai_with_retry(
            action_name,
            fn,
            max_retries=self._max_retries,
            base_backoff_sec=self._base_backoff_sec,
        )

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate a plain-text response from Gemini."""
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        )
        response = self._execute_with_retry(
            "Upstream LLM request",
            lambda: client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            ),
        )
        return (response.text or "").strip()

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        """Generate structured JSON validated against a Pydantic model."""
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.1,
        )
        response = self._execute_with_retry(
            "Upstream structured LLM request",
            lambda: client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            if isinstance(response.parsed, response_schema):
                return response.parsed
            return response_schema.model_validate(response.parsed)
        return response_schema.model_validate_json(response.text or "{}")


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Instantiate the configured LLM provider from settings."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()
    if provider == "gemini":
        return GeminiLLMProvider(api_key=cfg.gemini_api_key, model=cfg.llm_model)
    raise ValueError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider!r}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

