"""Embedding abstraction, local FastEmbed (`BAAI/bge-small-en-v1.5`), and Gemini embeddings."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from typing import Protocol

from app.config import (
    Settings,
    execute_genai_with_retry,
    extract_retry_delay_seconds,
    get_settings,
    is_retryable_genai_error,
)
from app.exceptions import LLMServiceError


class Embedder(Protocol):
    """Protocol for dense text embedding providers."""

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document texts into dense float vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query into a dense float vector."""
        ...


class LocalFastEmbedder:
    """Offline ONNX text embedder backed by `fastembed` (`BAAI/bge-small-en-v1.5`, 384 dims)."""

    def __init__(
        self,
        model_name: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._model_name = model_name or cfg.local_embedding_model
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
                self._model = TextEmbedding(model_name=self._model_name, cache_dir=cache_dir)
        return self._model

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        """Embed document texts in bounded batches so query embeddings can interleave."""
        if not texts:
            return []
        model = self._get_model()
        items = list(texts)
        step = max(1, batch_size)
        results: list[list[float]] = []
        for start in range(0, len(items), step):
            batch = items[start : start + step]
            with self._lock:
                vectors = list(model.embed(batch))
            results.extend([float(v) for v in vec.tolist()] for vec in vectors)
        return results

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query locally using FastEmbed."""
        model = self._get_model()
        with self._lock:
            if hasattr(model, "query_embed"):
                vec = next(iter(model.query_embed(text)))
            else:
                vec = next(iter(model.embed([text])))
        return [float(v) for v in vec.tolist()]


class GeminiEmbedder:
    """Batched text embedder backed by the `google-genai` SDK with 429/503 retries and cooldown."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 32,
        max_retries: int = 5,
        base_backoff_sec: float = 2.0,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._api_key = api_key if api_key is not None else cfg.gemini_api_key
        self._model = model or cfg.embedding_model
        self._batch_size = max(1, batch_size)
        self._max_retries = max(0, max_retries)
        self._base_backoff_sec = base_backoff_sec
        self._client = None
        self._rate_lock = threading.Lock()
        self._cooldown_until = 0.0

    def _get_client(self):
        if not self._api_key:
            raise LLMServiceError(
                "GEMINI_API_KEY is not configured. Set it in .env before embedding documents or queries."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _run_serialized(self, fn):
        """Serialize embedding calls across concurrent requests and honor shared 429 cooldowns."""
        with self._rate_lock:
            remaining = self._cooldown_until - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            try:
                return execute_genai_with_retry(
                    "Gemini embedding request",
                    fn,
                    max_retries=self._max_retries,
                    base_backoff_sec=self._base_backoff_sec,
                )
            except Exception as exc:
                if is_retryable_genai_error(exc):
                    delay = extract_retry_delay_seconds(exc) or 30.0
                    self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)
                raise

    def _embed_single(self, client, text: str) -> list[float]:
        response = self._run_serialized(
            lambda: client.models.embed_content(
                model=self._model,
                contents=text,
            )
        )

        embeddings = getattr(response, "embeddings", None) or []
        if not embeddings:
            raise LLMServiceError("Gemini returned no embedding for input text.")
        return [float(v) for v in embeddings[0].values]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks in batches using explicit Content items with retries and fallback."""
        if not texts:
            return []

        from google.genai import types

        client = self._get_client()
        vectors: list[list[float]] = []
        items = list(texts)
        for start in range(0, len(items), self._batch_size):
            batch = items[start : start + self._batch_size]
            # Wrap each string in its own Content so multimodal models (e.g. gemini-embedding-2)
            # do not collapse a list[str] into a single multi-part Content.
            content_batch = [
                types.Content(parts=[types.Part.from_text(text=text)])
                for text in batch
            ]
            response = self._run_serialized(
                lambda cb=content_batch: client.models.embed_content(
                    model=self._model,
                    contents=cb,
                )
            )

            embeddings = getattr(response, "embeddings", None) or []
            if len(embeddings) == len(batch):
                for emb in embeddings:
                    vectors.append([float(v) for v in emb.values])
            else:
                for text in batch:
                    vectors.append(self._embed_single(client, text))

        if len(vectors) != len(items):
            raise LLMServiceError(
                f"Expected {len(items)} embeddings from Gemini, received {len(vectors)}."
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        result = self.embed_texts([text])
        return result[0]


def get_embedder(settings: Settings | None = None) -> Embedder:
    """Instantiate the configured embedding provider (`local` by default, or `gemini`)."""
    cfg = settings or get_settings()
    provider = cfg.embedding_provider.strip().lower()
    if provider == "local":
        return LocalFastEmbedder(model_name=cfg.local_embedding_model, settings=cfg)
    if provider == "gemini":
        return GeminiEmbedder(settings=cfg)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {cfg.embedding_provider!r}")
