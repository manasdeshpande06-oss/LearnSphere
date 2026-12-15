"""Pytest suite for SM-2 Flashcards, Active Recall reviews, and Dashboard Insights."""

from __future__ import annotations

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
from app.main import create_app
from app.observability.tracing import RAGTracer
from app.retrieval.hybrid_search import tokenize_for_bm25
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore
from app.workflows.rag_graph import GroundedAnswer, RelevanceGrade
from app.workflows.recall_generator import FlashcardDeckDraft, FlashcardDraft

T = TypeVar("T", bound=BaseModel)


class RecallHashEmbedder:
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


class RecallInsightsStubLLM:
    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        return "AdamW decouples weight decay from gradient scaling."

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        if response_schema is FlashcardDeckDraft:
            return FlashcardDeckDraft(
                cards=[
                    FlashcardDraft(
                        question="What does AdamW decouple from gradient updates [ml_notes.pdf, p. 1]?",
                        answer="Weight decay is decoupled from adaptive gradient scaling.",
                        citation="[ml_notes.pdf, p. 1]",
                    ),
                    FlashcardDraft(
                        question="What smoothing constant k does RRF typically use?",
                        answer="Reciprocal Rank Fusion uses k = 60.",
                        citation="[ml_notes.pdf, p. 1]",
                    ),
                    FlashcardDraft(
                        question="Which metric checks top-5 hit presence?",
                        answer="Recall@5 measures whether the expected page appears in top 5.",
                        citation="[nonexistent.pdf, p. 99]",  # Should fall back to verified label
                    ),
                ]
            )  # type: ignore[return-value]
        if response_schema is RelevanceGrade:
            return RelevanceGrade(is_relevant=True, reason="Grounded")  # type: ignore[return-value]
        if response_schema is GroundedAnswer:
            return GroundedAnswer(
                answer="AdamW decouples weight decay from adaptive gradient updates.",
                citations=["[ml_notes.pdf, p. 1]"],
            )  # type: ignore[return-value]
        raise ValueError(f"Unsupported schema: {response_schema}")


@pytest.fixture()
def recall_client(tmp_path):
    db_path = tmp_path / "recall_insights.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    store = QdrantVectorStore(location=":memory:", collection_name="recall_insights_chunks")
    embedder = RecallHashEmbedder()
    reranker = FlashRankReranker(enabled=False)
    llm = RecallInsightsStubLLM()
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
        yield client

    app.dependency_overrides.clear()
    engine.dispose()


def test_flashcard_generation_sm2_review_and_dashboard_insights(recall_client: TestClient) -> None:
    token = recall_client.post("/api/auth/demo").json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Empty state insights
    empty_insights = recall_client.get("/api/dashboard/insights", headers=headers)
    assert empty_insights.status_code == 200
    assert empty_insights.json()["total_sources"] == 0
    assert empty_insights.json()["total_cards_generated"] == 0
    assert empty_insights.json()["study_tip"]

    # 2. Ingest PDF and ask one question
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "AdamW decouples weight decay from adaptive gradients. RRF uses k=60. Recall@5 checks top 5.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    up = recall_client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("ml_notes.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    source_id = up.json()["source_id"]

    q_res = recall_client.post(
        "/api/query",
        headers=headers,
        json={"query": "What does AdamW decouple?", "source_id": source_id},
    )
    assert q_res.status_code == 200

    # 3. Generate flashcards (optional source_id supported too)
    gen = recall_client.post(
        "/api/recall/generate",
        headers=headers,
        json={"source_id": None, "count": 3},
    )
    assert gen.status_code == 200, gen.text
    cards = gen.json()["cards"]
    assert len(cards) == 3
    assert "[ml_notes.pdf, p. 1]" not in cards[0]["question"]
    assert cards[2]["citation"] == "[ml_notes.pdf, p. 1]"

    # 4. Due queue contains all 3 newly generated cards
    due_before = recall_client.get("/api/recall/due", headers=headers)
    assert due_before.status_code == 200
    assert due_before.json()["total_cards"] == 3
    assert due_before.json()["due_count"] == 3

    card1_id = cards[0]["id"]
    card2_id = cards[1]["id"]

    # Review card 1 three times ("good", "good", "easy") so interval_days >= 7 (mastered)
    r1 = recall_client.post("/api/recall/review", headers=headers, json={"card_id": card1_id, "confidence": "good"})
    assert r1.status_code == 200
    assert r1.json()["interval_days"] == 1
    assert r1.json()["repetitions"] == 1

    r2 = recall_client.post("/api/recall/review", headers=headers, json={"card_id": card1_id, "confidence": "good"})
    assert r2.status_code == 200
    assert r2.json()["interval_days"] == 6

    r3 = recall_client.post("/api/recall/review", headers=headers, json={"card_id": card1_id, "confidence": "easy"})
    assert r3.status_code == 200
    assert r3.json()["interval_days"] >= 7

    # Review card 2 as "again" -> resets repetitions=0, interval=1, logs incorrect attempt
    r_again = recall_client.post("/api/recall/review", headers=headers, json={"card_id": card2_id, "confidence": "again"})
    assert r_again.status_code == 200
    assert r_again.json()["repetitions"] == 0
    assert r_again.json()["interval_days"] == 1

    # Reviewed cards now have future next_review_at, leaving 1 due card (card 3)
    due_after = recall_client.get("/api/recall/due", headers=headers)
    assert due_after.status_code == 200
    assert due_after.json()["due_count"] == 1
    assert due_after.json()["total_cards"] == 3

    # 5. Dashboard insights reflects live aggregates
    insights = recall_client.get("/api/dashboard/insights", headers=headers)
    assert insights.status_code == 200
    body = insights.json()
    assert body["total_sources"] == 1
    assert body["total_questions_asked"] == 1
    assert body["total_cards_generated"] == 3
    assert body["cards_due_today"] == 1
    assert body["cards_mastered"] == 1
    assert body["mastery_pct"] == 33.3
    assert body["total_reviews"] == 4
    assert body["recall_accuracy_pct"] == 75.0
    assert len(body["recent_activity"]) >= 1

