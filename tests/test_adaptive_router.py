"""Pytest suite for 4-route Adaptive RAG Router and representative document sampling."""

from __future__ import annotations

import json
import math
from typing import TypeVar

import pymupdf
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.cache.query_cache import QueryCache
from app.db.database import get_db, init_db
from app.dependencies import (
    get_embedder,
    get_llm,
    get_query_cache,
    get_reranker,
    get_tracer,
    get_vector_store,
)
from app.ingestion.schemas import DocumentChunk
from app.main import create_app
from app.observability.tracing import RAGTracer
from app.retrieval.hybrid_search import tokenize_for_bm25
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore
from app.workflows.rag_graph import GroundedAnswer, RelevanceGrade, route_query

T = TypeVar("T", bound=BaseModel)


class RouterHashEmbedder:
    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize_for_bm25(text):
            vec[hash(tok) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_texts(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class SpyRouterLLM:
    def __init__(self) -> None:
        self.rewrite_calls: list[str] = []
        self.grade_calls = 0
        self.structured_prompts: list[str] = []
        self.stream_prompts: list[str] = []

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        self.rewrite_calls.append(prompt)
        return "Explain AdamW decoupled weight decay in simpler terms"

    def generate_text_stream(self, prompt: str, system_prompt: str | None = None):
        self.stream_prompts.append(prompt)
        if "flashcards" in prompt.lower():
            yield "Front: What does AdamW decouple? "
            yield "Back: It decouples weight decay from adaptive gradient updates."
        else:
            yield "This guide covers AdamW optimization and balanced retrieval."

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        if response_schema is RelevanceGrade:
            self.grade_calls += 1
            return RelevanceGrade(is_relevant=True, reason="Grounded")  # type: ignore[return-value]
        if response_schema is GroundedAnswer:
            self.structured_prompts.append(prompt)
            if "flashcards" in prompt.lower():
                return GroundedAnswer(
                    answer="Card 1: Front - AdamW? Back - Decouples weight decay from gradient scaling.",
                    citations=["[ml_guide.pdf, p. 1]"],
                )  # type: ignore[return-value]
            if "Representative Excerpts" in prompt:
                return GroundedAnswer(
                    answer="Summary: The notes explain AdamW optimization and B+Tree indexing.",
                    citations=["[ml_guide.pdf, p. 1]"],
                )  # type: ignore[return-value]
            return GroundedAnswer(
                answer="AdamW decouples weight decay from adaptive gradient scaling [ml_guide.pdf, p. 1].",
                citations=["[ml_guide.pdf, p. 1]"],
            )  # type: ignore[return-value]
        raise ValueError(f"Unsupported schema: {response_schema}")


@pytest.fixture()
def router_env(tmp_path):
    db_path = tmp_path / "router.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    store = QdrantVectorStore(location=":memory:", collection_name="router_chunks")
    embedder = RouterHashEmbedder()
    reranker = FlashRankReranker(enabled=False)
    llm = SpyRouterLLM()
    cache = QueryCache(ttl_seconds=600.0, max_size=128)
    tracer = RAGTracer(public_key="", secret_key="")

    app = create_app()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_reranker] = lambda: reranker
    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_query_cache] = lambda: cache
    app.dependency_overrides[get_tracer] = lambda: tracer

    with TestClient(app) as client:
        yield client, store, llm, cache

    app.dependency_overrides.clear()
    engine.dispose()


def _parse_sse(lines) -> list[dict]:
    out = []
    for raw in lines:
        line = raw.strip()
        if line.startswith("data:"):
            out.append(json.loads(line[5:].strip()))
    return out


def test_route_query_classifies_all_four_routes() -> None:
    assert route_query("Hi") == "chitchat"
    assert route_query("Thanks!") == "chitchat"
    assert route_query("Who are you?") == "chitchat"

    assert route_query("Summarize this PDF") == "global_study"
    assert route_query("Make 3 flashcards from this") == "global_study"
    assert route_query("Quiz me on the key concepts") == "global_study"
    assert route_query("What is this video about?") == "global_study"

    history = [
        {"role": "user", "content": "What is AdamW?"},
        {"role": "assistant", "content": "AdamW decouples weight decay from adaptive gradients."},
    ]
    assert route_query("Explain that simpler", chat_history=history) == "followup_rewrite"
    assert route_query("Explain that simpler", chat_history=None) == "factual"
    assert route_query("What is the standard RRF constant k?", chat_history=history) == "factual"


def test_get_representative_chunks_samples_head_and_spaced_tail() -> None:
    store = QdrantVectorStore(location=":memory:", collection_name="rep_sample")
    embedder = RouterHashEmbedder()
    chunks = [
        DocumentChunk(
            chunk_id=f"s1:{i}",
            source_id="s1",
            source_name="book.pdf",
            source_type="pdf",
            chunk_index=i,
            text=f"Section {i} discusses topic {i}.",
            token_count=6,
            page_number=i + 1,
        )
        for i in range(20)
    ]
    store.upsert_chunks(1, chunks, embedder.embed_texts([c.text for c in chunks]))

    sampled = store.get_representative_chunks(user_id=1, source_id="s1", limit=8)
    assert len(sampled) == 8
    assert isinstance(sampled[0], dict)
    assert [c["chunk_index"] for c in sampled[:3]] == [0, 1, 2]
    assert sampled[-1]["chunk_index"] == 19
    assert sampled[0]["citation_label"] == "[book.pdf, p. 1]"


def test_chitchat_bypasses_qdrant_and_returns_friendly_reply(router_env, monkeypatch) -> None:
    client, store, llm, _ = router_env
    token = client.post("/api/auth/demo").json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    def forbid_qdrant(*args, **kwargs):
        raise AssertionError("Qdrant should not be queried for chitchat")

    monkeypatch.setattr(store, "search_dense", forbid_qdrant)
    monkeypatch.setattr(store, "get_chunks", forbid_qdrant)
    monkeypatch.setattr(store, "get_representative_chunks", forbid_qdrant)

    res = client.post("/api/query", headers=headers, json={"query": "Hi"})
    assert res.status_code == 200
    body = res.json()
    assert body["refused"] is False
    assert body["citations"] == []
    assert "LearnSphere" in body["answer"]
    assert llm.grade_calls == 0

    with client.stream("POST", "/api/query/stream", headers=headers, json={"query": "Thanks!"}) as stream_resp:
        assert stream_resp.status_code == 200
        events = _parse_sse(stream_resp.iter_lines())
    done = [e for e in events if e.get("type") == "done"][0]
    assert done["refused"] is False
    assert done["citations"] == []


def test_global_study_uses_representative_sampling_for_summary_and_flashcards(
    router_env, monkeypatch
) -> None:
    client, store, llm, _ = router_env
    token = client.post("/api/auth/demo").json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    doc = pymupdf.open()
    for p in range(1, 5):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"Page {p}: AdamW decouples weight decay and B+Trees enable fast range scans.",
        )
    pdf_bytes = doc.tobytes()
    doc.close()

    up = client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("ml_guide.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201

    rep_calls = 0
    orig_rep = store.get_representative_chunks

    def spy_rep(*args, **kwargs):
        nonlocal rep_calls
        rep_calls += 1
        return orig_rep(*args, **kwargs)

    monkeypatch.setattr(store, "get_representative_chunks", spy_rep)

    res_sum = client.post("/api/query", headers=headers, json={"query": "Summarize this PDF"})
    assert res_sum.status_code == 200
    data_sum = res_sum.json()
    assert data_sum["refused"] is False
    assert data_sum["citations"] == ["[ml_guide.pdf, p. 1]"]
    assert "[ml_guide.pdf" not in data_sum["answer"]
    assert llm.grade_calls == 0  # global_study bypasses grade_relevance

    with client.stream(
        "POST",
        "/api/query/stream",
        headers=headers,
        json={"query": "Make 3 flashcards from this"},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        events = _parse_sse(stream_resp.iter_lines())

    token_text = "".join(e["content"] for e in events if e.get("type") == "token")
    done = [e for e in events if e.get("type") == "done"][0]
    assert "Front:" in token_text
    assert done["refused"] is False
    assert len(done["citations"]) >= 1
    assert rep_calls == 2


def test_followup_rewrite_uses_history_before_retrieval(router_env, monkeypatch) -> None:
    client, store, llm, _ = router_env
    token = client.post("/api/auth/demo").json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "AdamW decouples weight decay from adaptive gradient scaling.")
    pdf_bytes = doc.tobytes()
    doc.close()

    up = client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("ml_guide.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    source_id = up.json()["source_id"]

    # Turn 1 persists into SQLite ChatMessages
    t1 = client.post(
        "/api/query",
        headers=headers,
        json={"query": "What does AdamW decouple?", "source_id": source_id},
    )
    assert t1.status_code == 200
    assert t1.json()["refused"] is False

    seen_search_queries: list[str] = []
    from app.retrieval.hybrid_search import HybridSearcher

    orig_search = HybridSearcher.search

    def spy_search(self, user_id, query, top_k=10, source_id=None):
        seen_search_queries.append(query)
        return orig_search(self, user_id=user_id, query=query, top_k=top_k, source_id=source_id)

    monkeypatch.setattr(HybridSearcher, "search", spy_search)

    # Turn 2 is pronoun-dependent and loads Turn 1 from SQLite automatically
    t2 = client.post(
        "/api/query",
        headers=headers,
        json={"query": "Explain that simpler", "source_id": source_id},
    )
    assert t2.status_code == 200
    assert len(llm.rewrite_calls) == 1
    assert "What does AdamW decouple?" in llm.rewrite_calls[0]
    assert seen_search_queries == ["Explain AdamW decoupled weight decay in simpler terms"]

