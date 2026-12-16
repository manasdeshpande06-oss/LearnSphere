"""Pytest suite for Phase 4 demo isolation, TTL cleanup, sliding-window rate limits, input caps, and SSE error sanitization."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import TypeVar

import pymupdf
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.auth import cleanup_expired_demo_users
from app.auth.rate_limit import SlidingWindowRateLimiter, rate_limiter
from app.cache.query_cache import QueryCache
from app.config import Settings
from app.db.database import get_db, init_db
from app.db.models import Documents, Users
from app.dependencies import (
    get_embedder,
    get_llm,
    get_query_cache,
    get_reranker,
    get_tracer,
    get_vector_store,
)
from app.exceptions import LLMServiceError
from app.main import create_app
from app.observability.tracing import RAGTracer
from app.retrieval.hybrid_search import tokenize_for_bm25
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore
from app.workflows.rag_graph import GroundedAnswer, RelevanceGrade

T = TypeVar("T", bound=BaseModel)


class Phase4HashEmbedder:
    def __init__(self, dim: int = 32) -> None:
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


class Phase4StubLLM:
    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        return "Stub"

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        if response_schema is RelevanceGrade:
            return RelevanceGrade(is_relevant=True, reason="Grounded")  # type: ignore[return-value]
        if response_schema is GroundedAnswer:
            return GroundedAnswer(
                answer="AdamW decouples weight decay.",
                citations=[],
            )  # type: ignore[return-value]
        raise ValueError(f"Unsupported schema {response_schema}")


@pytest.fixture()
def phase4_env(tmp_path):
    rate_limiter.reset()
    db_path = tmp_path / "phase4.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    store = QdrantVectorStore(location=":memory:", collection_name="phase4_chunks")
    embedder = Phase4HashEmbedder()
    reranker = FlashRankReranker(enabled=False)
    llm = Phase4StubLLM()
    cache = QueryCache(ttl_seconds=600.0, max_size=64)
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
        yield client, TestingSessionLocal, store, app

    rate_limiter.reset()
    app.dependency_overrides.clear()
    engine.dispose()


def test_demo_users_are_isolated_and_sample_seeding_works(phase4_env, monkeypatch) -> None:
    client, _, store, _ = phase4_env

    # Enable sample seeding for this test
    seeded_settings = Settings(demo_seed_sample=True)
    monkeypatch.setattr("app.api.auth.get_settings", lambda: seeded_settings)

    demo_a = client.post("/api/auth/demo").json()
    demo_b = client.post("/api/auth/demo").json()
    assert demo_a["user"]["id"] != demo_b["user"]["id"]
    assert demo_a["user"]["email"] != demo_b["user"]["email"]

    headers_a = {"Authorization": f"Bearer {demo_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {demo_b['access_token']}"}

    # Upload an extra PDF as Demo A; Demo B must never see Demo A's upload
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Private secret note owned only by demo user A.")
    pdf_bytes = doc.tobytes()
    doc.close()

    up_a = client.post(
        "/api/ingest/pdf",
        headers=headers_a,
        files={"file": ("demo_a_only.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_a.status_code == 201
    source_a = up_a.json()["source_id"]

    docs_b = client.get("/api/ingest/documents", headers=headers_b).json()
    assert all(d["source_id"] != source_a for d in docs_b)
    assert any(d["source_name"] == "ml_systems_notes.pdf" for d in docs_b)

    # Even if Qdrant seeding fails, /api/auth/demo must still succeed cleanly
    monkeypatch.setattr(
        store,
        "upsert_chunks",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("Simulated Qdrant outage")),
    )
    demo_c = client.post("/api/auth/demo")
    assert demo_c.status_code == 200
    assert demo_c.json()["access_token"]


def test_cleanup_expired_demo_users_preserves_normal_and_fresh_users(phase4_env) -> None:
    client, SessionLocal, store, _ = phase4_env

    # Create 1 normal user, 1 expired demo user, and 1 fresh demo user
    reg = client.post(
        "/api/auth/register",
        json={"email": "regular@learnsphere.ai", "password": "secure-password-123"},
    )
    normal_id = reg.json()["user"]["id"]
    demo_expired = client.post("/api/auth/demo").json()["user"]
    demo_fresh = client.post("/api/auth/demo").json()["user"]

    from app.ingestion.schemas import DocumentChunk

    for uid in (normal_id, demo_expired["id"], demo_fresh["id"]):
        chunk = DocumentChunk(
            chunk_id=f"u{uid}:0",
            source_id=f"src_{uid}",
            source_name="notes.pdf",
            source_type="pdf",
            chunk_index=0,
            text=f"Content for user {uid}",
            token_count=4,
            page_number=1,
        )
        store.upsert_chunks(uid, [chunk], [[0.1] * 32])

    db = SessionLocal()
    try:
        expired_row = db.query(Users).filter(Users.id == demo_expired["id"]).first()
        assert expired_row is not None
        expired_row.created_at = datetime.now(timezone.utc) - timedelta(hours=30)
        db.add(
            Documents(
                user_id=expired_row.id,
                source_id=f"src_{expired_row.id}",
                source_name="notes.pdf",
                source_type="pdf",
                chunk_count=1,
            )
        )
        db.commit()

        removed = cleanup_expired_demo_users(db, store, ttl_hours=24)
        assert removed == 1

        remaining_ids = {u.id for u in db.query(Users).all()}
        assert normal_id in remaining_ids
        assert demo_fresh["id"] in remaining_ids
        assert demo_expired["id"] not in remaining_ids
        assert store.get_chunks(demo_expired["id"]) == []
        assert len(store.get_chunks(normal_id)) == 1
        assert len(store.get_chunks(demo_fresh["id"])) == 1
    finally:
        db.close()


def test_rate_limiter_enforces_429_and_recovers_after_window(phase4_env, monkeypatch) -> None:
    # 1. Unit test sliding window recovery
    limiter = SlidingWindowRateLimiter()
    fake_now = {"t": 100.0}
    monkeypatch.setattr("app.auth.rate_limit.time.monotonic", lambda: fake_now["t"])
    assert limiter.check("k", limit=2, window_seconds=10.0)[0] is True
    assert limiter.check("k", limit=2, window_seconds=10.0)[0] is True
    allowed, retry_after = limiter.check("k", limit=2, window_seconds=10.0)
    assert allowed is False
    assert retry_after >= 1

    fake_now["t"] = 111.0
    assert limiter.check("k", limit=2, window_seconds=10.0)[0] is True

    # 2. HTTP dependency enforcement with X-Forwarded-For and user buckets
    client, _, _, _ = phase4_env
    rate_limiter.reset()
    rl_settings = Settings(
        rate_limit_enabled=True,
        rate_limit_demo_per_hour=2,
        rate_limit_query_per_min=2,
        demo_seed_sample=False,
    )
    monkeypatch.setattr("app.auth.rate_limit.get_settings", lambda: rl_settings)

    ip_headers = {"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}
    r1 = client.post("/api/auth/demo", headers=ip_headers)
    r2 = client.post("/api/auth/demo", headers=ip_headers)
    r3 = client.post("/api/auth/demo", headers=ip_headers)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1

    # Different IP still gets access, then test user-level query limiter
    user_hdrs = {"Authorization": f"Bearer {r1.json()['access_token']}"}
    assert client.post("/api/query", headers=user_hdrs, json={"query": "Hi"}).status_code == 200
    assert client.post("/api/query", headers=user_hdrs, json={"query": "Hello"}).status_code == 200
    q3 = client.post("/api/query", headers=user_hdrs, json={"query": "Hey"})
    assert q3.status_code == 429
    assert "Retry-After" in q3.headers


def test_input_caps_return_422_and_stream_sanitizes_errors(phase4_env) -> None:
    client, _, _, app = phase4_env
    token = client.post("/api/auth/demo").json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # QueryRequest chat_history > 10 items, invalid role, and > 2000 chars
    too_many_turns = [{"role": "user", "content": "hi"} for _ in range(11)]
    assert (
        client.post(
            "/api/query",
            headers=headers,
            json={"query": "What is AdamW?", "chat_history": too_many_turns},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/query",
            headers=headers,
            json={"query": "What is AdamW?", "chat_history": [{"role": "system", "content": "hack"}]},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/query",
            headers=headers,
            json={"query": "What is AdamW?", "chat_history": [{"role": "user", "content": "x" * 2001}]},
        ).status_code
        == 422
    )

    # RecallGradeRequest > 4000 chars
    assert (
        client.post(
            "/api/recall/grade",
            headers=headers,
            json={
                "source_id": "s1",
                "question": "q" * 4001,
                "user_answer": "ans",
                "expected_answer": "exp",
            },
        ).status_code
        == 422
    )

    # StudyPlanCreateRequest keywords > 10 items or > 64 chars
    assert (
        client.post(
            "/api/study/create",
            headers=headers,
            json={
                "title": "T",
                "subject": "S",
                "goal": "G",
                "academicLevel": "L",
                "difficulty": "Easy",
                "language": "En",
                "learningStyle": "Visual",
                "keywords": [f"k{i}" for i in range(11)],
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/study/create",
            headers=headers,
            json={
                "title": "T",
                "subject": "S",
                "goal": "G",
                "academicLevel": "L",
                "difficulty": "Easy",
                "language": "En",
                "learningStyle": "Visual",
                "keywords": ["k" * 65],
            },
        ).status_code
        == 422
    )

    # /api/query/stream never leaks raw internal exception / API key text in SSE error events
    class BrokenStreamLLM:
        def generate_text(self, *args, **kwargs):
            raise LLMServiceError("SECRET_INTERNAL_STACKTRACE_TOKEN")

        def generate_structured(self, *args, **kwargs):
            raise LLMServiceError("SECRET_INTERNAL_STACKTRACE_TOKEN")

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "AdamW decouples weight decay from adaptive gradients.")
    pdf_bytes = doc.tobytes()
    doc.close()
    assert (
        client.post(
            "/api/ingest/pdf",
            headers=headers,
            files={"file": ("notes.pdf", pdf_bytes, "application/pdf")},
        ).status_code
        == 201
    )

    app.dependency_overrides[get_llm] = lambda: BrokenStreamLLM()
    with client.stream(
        "POST",
        "/api/query/stream",
        headers=headers,
        json={"query": "What does AdamW decouple?"},
    ) as resp:
        events = [
            json.loads(line.strip()[5:].strip())
            for line in resp.iter_lines()
            if line.strip().startswith("data:")
        ]

    error_events = [e for e in events if e.get("type") == "error"]
    assert len(error_events) == 1
    assert "SECRET_INTERNAL_STACKTRACE_TOKEN" not in error_events[0]["detail"]
    assert "busy or unavailable" in error_events[0]["detail"]

