"""End-to-end tests covering fresh upload, multi-PDF/YouTube switching, re-selection, and isolation."""

from __future__ import annotations

import json
from typing import Any

import fitz
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.cache.query_cache import QueryCache
from app.config import LLMProvider
from app.db.database import get_db, init_db
from app.dependencies import (
    get_embedder,
    get_llm,
    get_query_cache,
    get_reranker,
    get_vector_store,
)
from app.ingestion.schemas import RawSegment
from app.main import create_app
from app.retrieval.vector_store import PgVectorStore
from app.workflows.rag_graph import (
    EMPTY_LIBRARY_STUDY_MESSAGE,
    REFUSAL_MESSAGE,
    GroundedAnswer,
    RelevanceGrade,
)
from app.workflows.recall_generator import (
    FlashcardDeckDraft,
    FlashcardDraft,
    RecallQuestionItem,
    RecallQuestionSet,
)


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if payload:
            events.append(json.loads(payload))
    return events


class TopicEmbedder:
    """Deterministic orthogonal embedder separating databases, biology, and video topics."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if any(k in lower for k in ("btree", "postgres", "database", "index")):
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif any(k in lower for k in ("mitochondria", "atp", "cellular", "biology")):
                vectors.append([0.0, 1.0, 0.0, 0.0])
            elif any(k in lower for k in ("attention", "transformer", "positional", "lecture")):
                vectors.append([0.0, 0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 0.0, 1.0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class TopicReranker:
    """Scores matching-topic chunks high and unrelated cake queries below refusal threshold."""

    def rerank(self, query: str, chunks: list, top_k: int = 5) -> list:
        q_lower = query.lower()
        scored = []
        for idx, chunk in enumerate(chunks):
            c_lower = chunk.text.lower()
            if "cake" in q_lower or "recipe" in q_lower:
                score = 0.001
            elif ("btree" in q_lower or "postgres" in q_lower) and "btree" in c_lower:
                score = 0.92 - idx * 0.01
            elif ("mitochondria" in q_lower or "atp" in q_lower) and "mitochondria" in c_lower:
                score = 0.92 - idx * 0.01
            elif ("attention" in q_lower or "transformer" in q_lower) and "attention" in c_lower:
                score = 0.92 - idx * 0.01
            else:
                score = 0.40
            scored.append(
                chunk.model_copy(update={"score": score, "retrieval_method": "flashrank"})
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class EchoContextLLM(LLMProvider):
    """Echoes the first retrieved source snippet so cross-source leakage is immediately detectable."""

    def _extract_first_snippet(self, prompt: str) -> str:
        for marker in ("Content: ", "Excerpt: "):
            if marker in prompt:
                after = prompt.split(marker, 1)[1]
                return after.splitlines()[0].strip()
        return prompt[:120].strip()

    def _extract_first_citation(self, prompt: str) -> str:
        for line in prompt.splitlines():
            if line.startswith("Citation: "):
                return line.removeprefix("Citation: ").strip()
        return "[source, p. 1]"

    def generate_structured(self, prompt: str, response_schema, system_prompt: str | None = None):
        if response_schema is RelevanceGrade:
            lower = prompt.lower()
            is_rel = "cake" not in lower and "recipe" not in lower
            return RelevanceGrade(is_relevant=is_rel, reason="Mock topic relevance check.")

        snippet = self._extract_first_snippet(prompt)
        citation = self._extract_first_citation(prompt)

        if response_schema is GroundedAnswer:
            return GroundedAnswer(
                answer=f"Based on the selected material: {snippet}",
                citations=[citation],
            )

        if response_schema is FlashcardDeckDraft:
            return FlashcardDeckDraft(
                cards=[
                    FlashcardDraft(
                        question=f"What does this material state about: {snippet[:45]}?",
                        answer=snippet,
                        citation=citation,
                    )
                ]
            )

        if response_schema is RecallQuestionSet:
            return RecallQuestionSet(
                questions=[
                    RecallQuestionItem(
                        question_type="short_answer",
                        topic="Core Concept",
                        question=f"Explain: {snippet[:45]}",
                        options=[],
                        correct_option=None,
                        expected_answer=snippet,
                        explanation=snippet,
                        citation_label=citation,
                    )
                ]
            )

        raise ValueError(f"Unsupported schema: {response_schema}")

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        return self._extract_first_snippet(prompt)


def _setup_app(tmp_path):
    db_path = tmp_path / "e2e_sources.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    store = PgVectorStore(engine=engine)
    cache = QueryCache(ttl_seconds=600.0, max_size=256)
    app = create_app()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: TopicEmbedder()
    app.dependency_overrides[get_reranker] = lambda: TopicReranker()
    app.dependency_overrides[get_llm] = lambda: EchoContextLLM()
    app.dependency_overrides[get_query_cache] = lambda: cache
    return app, engine, TestingSessionLocal, store


def test_e2e_fresh_upload_multi_source_switching_and_isolation(tmp_path, monkeypatch) -> None:
    app, engine, TestingSessionLocal, store = _setup_app(tmp_path)

    # Mock YouTube transcript extraction cleanly
    def fake_parse_youtube(url: str, source_id: str) -> list[RawSegment]:
        return [
            RawSegment(
                source_id=source_id,
                source_name="attention_lecture.yt",
                source_type="youtube",
                text="Attention allows transformer models to weight positional context dynamically.",
                start_sec=75.0,
                ingestion_method="captions",
            )
        ]

    monkeypatch.setattr("app.api.ingest.parse_youtube", fake_parse_youtube)

    with TestClient(app) as client:
        # User 1 registers
        u1_res = client.post(
            "/api/auth/register",
            json={"email": "learner1@learnsphere.ai", "password": "strong-password-123"},
        )
        assert u1_res.status_code == 201
        h1 = {"Authorization": f"Bearer {u1_res.json()['access_token']}"}

        # 1. Fresh PDF A flow (Databases)
        pdf_a_bytes = _make_pdf_bytes("PostgreSQL uses BTree indexes to speed up range queries.")
        up_a = client.post(
            "/api/ingest/pdf",
            files={"file": ("databases_notes.pdf", pdf_a_bytes, "application/pdf")},
            headers=h1,
        )
        assert up_a.status_code == 201
        source_a = up_a.json()["source_id"]

        sum_a = client.post(
            "/api/query",
            json={"query": "Create a detailed summary of the uploaded content.", "source_id": source_a},
            headers=h1,
        )
        assert sum_a.status_code == 200
        sum_a_body = sum_a.json()
        assert sum_a_body["refused"] is False
        assert "BTree" in sum_a_body["answer"]
        assert "Upload a PDF" not in sum_a_body["answer"]

        chat_a = client.post(
            "/api/query/stream",
            json={"query": "What index structure does Postgres use?", "source_id": source_a},
            headers=h1,
        )
        assert chat_a.status_code == 200
        events_a = _parse_sse_events(chat_a.text)
        tokens_a = "".join(e["content"] for e in events_a if e["type"] == "token")
        done_a = [e for e in events_a if e["type"] == "done"][-1]
        assert done_a["refused"] is False
        assert "BTree" in tokens_a
        assert "[databases_notes.pdf, p. 1]" in done_a["citations"]

        flash_a = client.post(
            "/api/recall/generate",
            json={"source_id": source_a, "count": 3, "mode": "flashcards"},
            headers=h1,
        )
        assert flash_a.status_code == 201 or flash_a.status_code == 200
        assert len(flash_a.json()["cards"]) >= 1
        assert "BTree" in flash_a.json()["cards"][0]["answer"]

        # 2. Upload PDF B (Biology) and verify A -> B -> A switching isolation
        pdf_b_bytes = _make_pdf_bytes("Mitochondria synthesize ATP through cellular respiration.")
        up_b = client.post(
            "/api/ingest/pdf",
            files={"file": ("cell_biology.pdf", pdf_b_bytes, "application/pdf")},
            headers=h1,
        )
        assert up_b.status_code == 201
        source_b = up_b.json()["source_id"]

        sum_b = client.post(
            "/api/query",
            json={"query": "Create a detailed summary of the uploaded content.", "source_id": source_b},
            headers=h1,
        )
        assert sum_b.status_code == 200
        assert sum_b.json()["refused"] is False
        assert "Mitochondria" in sum_b.json()["answer"]
        assert "BTree" not in sum_b.json()["answer"]

        qa_b = client.post(
            "/api/query",
            json={"query": "What organelle produces ATP in cellular respiration?", "source_id": source_b},
            headers=h1,
        )
        assert qa_b.status_code == 200
        assert "Mitochondria" in qa_b.json()["answer"]
        assert "[cell_biology.pdf, p. 1]" in qa_b.json()["citations"]

        flash_b = client.post(
            "/api/recall/generate",
            json={"source_id": source_b, "count": 3, "mode": "flashcards"},
            headers=h1,
        )
        assert flash_b.status_code == 200
        assert "Mitochondria" in flash_b.json()["cards"][0]["answer"]
        assert "BTree" not in flash_b.json()["cards"][0]["answer"]

        # Switch back from B -> A
        qa_a_again = client.post(
            "/api/query",
            json={"query": "What index structure does Postgres use?", "source_id": source_a},
            headers=h1,
        )
        assert qa_a_again.status_code == 200
        assert "BTree" in qa_a_again.json()["answer"]
        assert "Mitochondria" not in qa_a_again.json()["answer"]

        # 3. Mixed YouTube + PDF switching
        up_yt = client.post(
            "/api/ingest/youtube",
            json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
            headers=h1,
        )
        assert up_yt.status_code == 201
        source_yt = up_yt.json()["source_id"]

        sum_yt = client.post(
            "/api/query",
            json={"query": "Summarize this video", "source_id": source_yt},
            headers=h1,
        )
        assert sum_yt.status_code == 200
        assert sum_yt.json()["refused"] is False
        assert "Attention" in sum_yt.json()["answer"]
        assert "[attention_lecture.yt, 01:15]" in sum_yt.json()["citations"]

        flash_yt = client.post(
            "/api/recall/generate",
            json={"source_id": source_yt, "count": 2, "mode": "flashcards"},
            headers=h1,
        )
        assert flash_yt.status_code == 200
        assert "Attention" in flash_yt.json()["cards"][0]["answer"]

        # 4. Out-of-scope / unrelated question on selected PDF A
        unrelated = client.post(
            "/api/query",
            json={"query": "What is the recipe for chocolate cake?", "source_id": source_a},
            headers=h1,
        )
        assert unrelated.status_code == 200
        unrelated_body = unrelated.json()
        assert unrelated_body["refused"] is True
        assert unrelated_body["citations"] == []
        assert unrelated_body["answer"] == REFUSAL_MESSAGE
        assert "Upload a PDF or add a YouTube lecture URL" not in unrelated_body["answer"]

        # 5. Simulate workspace reload via /api/documents and /api/sources + fresh store handle
        reloaded_docs = client.get("/api/documents", headers=h1)
        assert reloaded_docs.status_code == 200
        doc_ids = {d["source_id"] for d in reloaded_docs.json()}
        assert {source_a, source_b, source_yt}.issubset(doc_ids)

        sources_alias = client.get("/api/sources", headers=h1)
        assert sources_alias.status_code == 200
        assert {d["source_id"] for d in sources_alias.json()} == doc_ids

        # Simulate fresh PgVectorStore instance backed by same persisted DB
        app.dependency_overrides[get_vector_store] = lambda: PgVectorStore(engine=engine)
        reselected_sum = client.post(
            "/api/query",
            json={"query": "Create a study guide from these notes", "source_id": source_a},
            headers=h1,
        )
        assert reselected_sum.status_code == 200
        assert reselected_sum.json()["refused"] is False
        assert "BTree" in reselected_sum.json()["answer"]

        # 6a. Edge case: non-existent source_id
        missing_sum = client.post(
            "/api/query",
            json={"query": "Summarize this document", "source_id": "nonexistent_source_999"},
            headers=h1,
        )
        assert missing_sum.status_code == 200
        assert missing_sum.json()["refused"] is True
        assert missing_sum.json()["answer"] == EMPTY_LIBRARY_STUDY_MESSAGE

        missing_recall = client.post(
            "/api/recall/generate",
            json={"source_id": "nonexistent_source_999", "count": 3, "mode": "flashcards"},
            headers=h1,
        )
        assert missing_recall.status_code == 404

        # 6b. Edge case: strict user_id isolation
        u2_res = client.post(
            "/api/auth/register",
            json={"email": "learner2@learnsphere.ai", "password": "strong-password-123"},
        )
        assert u2_res.status_code == 201
        h2 = {"Authorization": f"Bearer {u2_res.json()['access_token']}"}

        assert client.get("/api/documents", headers=h2).json() == []
        u2_query_u1 = client.post(
            "/api/query",
            json={"query": "What index structure does Postgres use?", "source_id": source_a},
            headers=h2,
        )
        assert u2_query_u1.status_code == 200
        assert u2_query_u1.json()["refused"] is True
        assert u2_query_u1.json()["chunks_used"] == []

        u2_recall_u1 = client.post(
            "/api/recall/generate",
            json={"source_id": source_a, "count": 2, "mode": "flashcards"},
            headers=h2,
        )
        assert u2_recall_u1.status_code == 404

        # 6c. Cleanup removes User 1 chunks cleanly
        store.delete_user_chunks(user_id=u1_res.json()["user"]["id"])
        assert store.get_chunks(user_id=u1_res.json()["user"]["id"]) == []

    app.dependency_overrides.clear()
    engine.dispose()
