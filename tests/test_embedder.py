"""Unit tests for GeminiEmbedder batching and fallback behavior."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors, types

from app.retrieval.embedder import GeminiEmbedder


def test_gemini_embedder_wraps_each_text_as_separate_content() -> None:
    calls = []

    class FakeModels:
        def embed_content(self, *, model: str, contents):
            calls.append((model, contents))
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[float(i), 1.0]) for i, _ in enumerate(contents)]
            )

    embedder = GeminiEmbedder(api_key="fake-key", model="gemini-embedding-2", batch_size=10)
    embedder._client = SimpleNamespace(models=FakeModels())

    texts = [f"chunk {i}" for i in range(10)]
    vectors = embedder.embed_texts(texts)

    assert len(vectors) == 10
    assert len(calls) == 1
    sent_contents = calls[0][1]
    assert len(sent_contents) == 10
    assert all(isinstance(item, types.Content) for item in sent_contents)


def test_gemini_embedder_falls_back_to_single_calls_when_batch_collapses() -> None:
    calls = []

    class CollapsingFakeModels:
        def embed_content(self, *, model: str, contents):
            calls.append(contents)
            if isinstance(contents, list):
                # Simulate an endpoint returning only 1 embedding for a batch list
                return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0, 0.0])])
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(len(contents)), 1.0])])

    embedder = GeminiEmbedder(api_key="fake-key", model="gemini-embedding-2", batch_size=10)
    embedder._client = SimpleNamespace(models=CollapsingFakeModels())

    texts = ["alpha", "beta", "gamma"]
    vectors = embedder.embed_texts(texts)

    assert len(vectors) == 3
    assert vectors == [[5.0, 1.0], [4.0, 1.0], [5.0, 1.0]]
    # 1 batch call + 3 single fallback calls
    assert len(calls) == 4


def test_gemini_embedder_retries_on_429_respecting_retry_delay() -> None:
    attempts = 0
    sleep_calls: list[float] = []

    class RateLimitedModels:
        def embed_content(self, *, model: str, contents):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise errors.ClientError(
                    429,
                    {
                        "message": "Quota exceeded. Please retry in 31.4s.",
                        "status": "RESOURCE_EXHAUSTED",
                    },
                )
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 2.0]) for _ in contents]
            )

    embedder = GeminiEmbedder(api_key="fake-key", model="gemini-embedding-2", batch_size=10)
    embedder._client = SimpleNamespace(models=RateLimitedModels())

    with patch("app.config.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        vectors = embedder.embed_texts(["chunk 1", "chunk 2"])

    assert vectors == [[1.0, 2.0], [1.0, 2.0]]
    assert attempts == 2
    assert len(sleep_calls) == 1 and sleep_calls[0] >= 31.4

