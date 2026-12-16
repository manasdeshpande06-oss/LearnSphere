"""Unit tests for GeminiEmbedder batching and fallback behavior."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from google.genai import errors, types

from app.config import Settings
from app.ingestion.schemas import DocumentChunk
from app.retrieval.embedder import GeminiEmbedder, LocalFastEmbedder, get_embedder
from app.retrieval.vector_store import QdrantVectorStore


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


def test_get_embedder_defaults_to_local_and_supports_gemini() -> None:
    local = get_embedder(Settings(embedding_provider="local"))
    assert isinstance(local, LocalFastEmbedder)

    gemini = get_embedder(Settings(embedding_provider="gemini", gemini_api_key="test"))
    assert isinstance(gemini, GeminiEmbedder)


def test_local_fast_embedder_returns_384_dim_vectors() -> None:
    class FakeTextEmbedding:
        def embed(self, texts):
            return [np.ones(384, dtype=np.float32) * (i + 1) for i, _ in enumerate(texts)]

        def query_embed(self, _text):
            return iter([np.ones(384, dtype=np.float32) * 0.5])

    embedder = LocalFastEmbedder(model_name="BAAI/bge-small-en-v1.5")
    embedder._model = FakeTextEmbedding()

    doc_vecs = embedder.embed_texts(["chunk one", "chunk two"])
    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 384
    assert len(embedder.embed_query("query")) == 384


def test_local_fast_embedder_batches_32_with_identical_output() -> None:
    class DeterministicFakeTextEmbedding:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def embed(self, texts):
            items = list(texts)
            self.batch_sizes.append(len(items))
            return [np.array([float(len(t)), float(sum(ord(c) for c in t))], dtype=np.float32) for t in items]

    fake_model = DeterministicFakeTextEmbedding()
    embedder = LocalFastEmbedder(model_name="BAAI/bge-small-en-v1.5")
    embedder._model = fake_model

    texts = [f"segment-{i}" for i in range(70)]
    batched_vecs = embedder.embed_texts(texts)

    expected_vecs = [
        [float(v) for v in vec.tolist()]
        for vec in DeterministicFakeTextEmbedding().embed(texts)
    ]
    assert batched_vecs == expected_vecs
    assert fake_model.batch_sizes == [32, 32, 6]


def test_qdrant_vector_store_adapts_dynamically_to_new_embedder_dimension() -> None:
    store = QdrantVectorStore(location=":memory:", collection_name="dynamic_dim_test")
    chunk = DocumentChunk(
        chunk_id="c1:0",
        source_id="s1",
        source_name="notes.pdf",
        source_type="pdf",
        chunk_index=0,
        text="Test content",
        token_count=2,
        page_number=1,
    )

    # First indexed with Gemini-like 3072-dim vector
    store.upsert_chunks(1, [chunk], [[0.1] * 3072])
    # Searching with 384-dim query before re-index degrades safely without crashing
    assert store.search_dense(1, [0.1] * 384, top_k=5) == []

    # Re-upserting with 384-dim local vector recreates collection cleanly
    store.upsert_chunks(1, [chunk], [[0.2] * 384])
    hits = store.search_dense(1, [0.2] * 384, top_k=5)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1:0"

