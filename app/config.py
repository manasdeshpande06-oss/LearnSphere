"""Application configuration and provider-agnostic LLM factory."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, Protocol, TypeVar

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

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
    app_env: str = Field(default="development")
    gemini_api_key: str = Field(default="")
    llm_model: str = Field(default="gemini-3.8-flash")
    embedding_provider: str = Field(default="local")
    local_embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_model: str = Field(default="gemini-embedding-2")
    llm_input_cost_per_1m: float = Field(default=0.10, ge=0.0)
    llm_output_cost_per_1m: float = Field(default=0.40, ge=0.0)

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

    max_upload_mb: int = Field(default=25, ge=1)
    max_pdf_pages: int = Field(default=150, ge=1)

    demo_seed_sample: bool = Field(default=True)
    demo_ttl_hours: int = Field(default=24, ge=1)

    rate_limit_enabled: bool = Field(default=False)
    rate_limit_demo_per_hour: int = Field(default=5, ge=1)
    rate_limit_auth_per_hour: int = Field(default=20, ge=1)
    rate_limit_query_per_min: int = Field(default=30, ge=1)
    rate_limit_ingest_per_hour: int = Field(default=10, ge=1)
    rate_limit_recall_per_hour: int = Field(default=20, ge=1)

    cors_origins: Annotated[list[str], NoDecode] = Field(
        default=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
        ]
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        return [
                            str(item).strip().rstrip("/")
                            for item in parsed
                            if str(item).strip()
                        ]
                except json.JSONDecodeError:
                    pass
            return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
        if isinstance(value, (list, tuple, set)):
            return [str(item).strip().rstrip("/") for item in value if str(item).strip()]
        raise ValueError("CORS_ORIGINS must be a JSON array or comma-separated list of URLs.")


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


def is_daily_quota_exhausted(exc: Exception) -> bool:
    """Return True when Gemini reports a per-day quota exhaustion that retries cannot fix."""
    text = str(exc)
    if "PerDay" in text or "requests per day" in text.lower():
        return True
    match = _RETRY_DELAY_RE.search(text)
    if match and float(match.group(1)) > 120.0:
        return True
    return False


def is_retryable_genai_error(exc: Exception) -> bool:
    """Return True for transient 5xx server errors and short-window 429 rate-limit errors."""
    from google.genai import errors

    if is_daily_quota_exhausted(exc):
        return False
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


@dataclass(frozen=True)
class TokenUsage:
    """Prompt and completion token counts for an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0


def estimate_query_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_rate_per_1m: float = 0.10,
    output_rate_per_1m: float = 0.40,
) -> float:
    """Estimate USD cost from token counts and per-1M-token rates."""
    in_cost = (max(0, prompt_tokens) / 1_000_000.0) * max(0.0, input_rate_per_1m)
    out_cost = (max(0, completion_tokens) / 1_000_000.0) * max(0.0, output_rate_per_1m)
    return in_cost + out_cost


def extract_response_usage(
    response: Any,
    prompt_text: str,
    output_text: str,
) -> TokenUsage:
    """Read Gemini usage_metadata token counts with a deterministic character fallback."""
    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = getattr(usage, "prompt_token_count", None) if usage is not None else None
    completion_tokens = (
        getattr(usage, "candidates_token_count", None) if usage is not None else None
    )
    resolved_prompt = (
        int(prompt_tokens)
        if isinstance(prompt_tokens, int) and prompt_tokens > 0
        else max(1, len(prompt_text) // 4)
    )
    resolved_completion = (
        int(completion_tokens)
        if isinstance(completion_tokens, int) and completion_tokens > 0
        else max(1, len(output_text) // 4)
    )
    return TokenUsage(prompt_tokens=resolved_prompt, completion_tokens=resolved_completion)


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
        self._thread_local = threading.local()

    @property
    def last_usage(self) -> TokenUsage | None:
        """Return token usage from the most recent LLM call on the current thread."""
        return getattr(self._thread_local, "last_usage", None)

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
        output_text = (response.text or "").strip()
        self._thread_local.last_usage = extract_response_usage(
            response, f"{system_prompt or ''}\n{prompt}", output_text
        )
        return output_text

    def generate_text_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> Iterator[str]:
        """Stream plain-text token chunks progressively from Gemini."""
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        )
        stream = self._execute_with_retry(
            "Upstream streaming LLM request",
            lambda: client.models.generate_content_stream(
                model=self._model,
                contents=prompt,
                config=config,
            ),
        )
        collected_parts: list[str] = []
        last_chunk = None
        try:
            for chunk in stream:
                last_chunk = chunk
                text = getattr(chunk, "text", None) or ""
                if text:
                    collected_parts.append(text)
                    yield text
        except Exception as exc:
            # If the stream fails before yielding any tokens on a transient error, fall back to retryable call.
            if not collected_parts and is_retryable_genai_error(exc):
                full_text = self.generate_text(prompt=prompt, system_prompt=system_prompt)
                if full_text:
                    yield full_text
                return
            raise LLMServiceError(f"Upstream streaming LLM request failed: {exc}") from exc

        full_output = "".join(collected_parts).strip()
        self._thread_local.last_usage = extract_response_usage(
            last_chunk, f"{system_prompt or ''}\n{prompt}", full_output
        )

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
        raw_text = response.text or ""
        if getattr(response, "parsed", None) is not None:
            parsed = (
                response.parsed
                if isinstance(response.parsed, response_schema)
                else response_schema.model_validate(response.parsed)
            )
            self._thread_local.last_usage = extract_response_usage(
                response,
                f"{system_prompt or ''}\n{prompt}",
                raw_text or parsed.model_dump_json(),
            )
            return parsed
        parsed = response_schema.model_validate_json(raw_text or "{}")
        self._thread_local.last_usage = extract_response_usage(
            response, f"{system_prompt or ''}\n{prompt}", raw_text
        )
        return parsed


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

