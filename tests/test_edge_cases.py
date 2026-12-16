"""Pytest edge-case suite for cross-user isolation, corrupt uploads, invalid URLs, and refusal."""

from __future__ import annotations

import math
from typing import TypeVar

import pymupdf
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import get_db, init_db
from app.dependencies import get_embedder, get_llm, get_reranker, get_vector_store
from app.main import create_app
from app.retrieval.hybrid_search import tokenize_for_bm25
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore
from app.workflows.rag_graph import GroundedAnswer, RelevanceGrade

T = TypeVar("T", bound=BaseModel)


class OfflineHashEmbedder:
    """Deterministic offline embedder for FastAPI integration tests."""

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


class GuardrailStubLLM:
    """Stub LLM that never fabricates answers when no chunks are relevant."""

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        return "Stub"

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        if response_schema is RelevanceGrade:
            return RelevanceGrade(is_relevant=False, reason="No matching evidence")  # type: ignore[return-value]
        if response_schema is GroundedAnswer:
            return GroundedAnswer(answer="Should not be called", citations=[])  # type: ignore[return-value]
        raise ValueError(f"Unsupported schema {response_schema}")


@pytest.fixture()
def api_client(tmp_path):
    db_path = tmp_path / "edge_cases.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    store = QdrantVectorStore(location=":memory:", collection_name="edge_case_chunks")
    embedder = OfflineHashEmbedder()
    reranker = FlashRankReranker(enabled=False)
    llm = GuardrailStubLLM()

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

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
    engine.dispose()


def _register_and_header(client: TestClient, email: str) -> dict[str, str]:
    res = client.post(
        "/api/auth/register",
        json={"email": email, "password": "secure-password-123"},
    )
    assert res.status_code == 201, res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_cross_user_data_isolation(api_client: TestClient) -> None:
    headers_a = _register_and_header(api_client, "user_a@learnsphere.ai")
    headers_b = _register_and_header(api_client, "user_b@learnsphere.ai")

    pdf_bytes = _make_pdf_bytes("User A private lecture notes on AdamW optimizer.")
    upload_res = api_client.post(
        "/api/ingest/pdf",
        headers=headers_a,
        files={"file": ("secret_a.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201, upload_res.text
    source_id_a = upload_res.json()["source_id"]

    # User B does not see User A's document in /api/ingest/documents
    docs_b = api_client.get("/api/ingest/documents", headers=headers_b)
    assert docs_b.status_code == 200
    assert docs_b.json() == []

    # User B querying User A's source_id gets zero chunks and refusal
    query_b = api_client.post(
        "/api/query",
        headers=headers_b,
        json={"query": "What is AdamW?", "source_id": source_id_a},
    )
    assert query_b.status_code == 200, query_b.text
    payload = query_b.json()
    assert payload["refused"] is True
    assert payload["citations"] == []
    assert payload["chunks_used"] == []

    # User B trying to generate recall or grade against User A's source_id gets 404
    recall_gen_b = api_client.post(
        "/api/recall/generate",
        headers=headers_b,
        json={"source_id": source_id_a, "num_questions": 3},
    )
    assert recall_gen_b.status_code == 404

    recall_grade_b = api_client.post(
        "/api/recall/grade",
        headers=headers_b,
        json={
            "source_id": source_id_a,
            "question": "What is AdamW?",
            "user_answer": "An optimizer",
            "expected_answer": "Decoupled weight decay optimizer",
        },
    )
    assert recall_grade_b.status_code == 404


def test_invalid_and_corrupt_pdf_uploads_return_400(api_client: TestClient) -> None:
    headers = _register_and_header(api_client, "uploader@learnsphere.ai")

    # Non-PDF file extension
    non_pdf = api_client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("notes.txt", b"Plain text content", "text/plain")},
    )
    assert non_pdf.status_code == 400

    # Empty 0-byte PDF
    empty_pdf = api_client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty_pdf.status_code == 400

    # Corrupt PDF bytes
    corrupt_pdf = api_client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("corrupt.pdf", b"%PDF-1.4-not-actually-valid", "application/pdf")},
    )
    assert corrupt_pdf.status_code == 400

    # Blank 1-page PDF with no extractable text
    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_bytes = blank_doc.tobytes()
    blank_doc.close()
    blank_pdf = api_client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("blank.pdf", blank_bytes, "application/pdf")},
    )
    assert blank_pdf.status_code == 400


def test_invalid_youtube_url_returns_400(api_client: TestClient) -> None:
    headers = _register_and_header(api_client, "yt_tester@learnsphere.ai")

    bad_domain = api_client.post(
        "/api/ingest/youtube",
        headers=headers,
        json={"url": "https://example.com/watch?v=12345678901"},
    )
    assert bad_domain.status_code == 400

    malformed = api_client.post(
        "/api/ingest/youtube",
        headers=headers,
        json={"url": "not-a-valid-youtube-link"},
    )
    assert malformed.status_code == 400


def test_empty_and_whitespace_query_returns_422(api_client: TestClient) -> None:
    headers = _register_and_header(api_client, "query_tester@learnsphere.ai")

    empty_q = api_client.post("/api/query", headers=headers, json={"query": ""})
    assert empty_q.status_code == 422

    whitespace_q = api_client.post("/api/query", headers=headers, json={"query": "   \t\n  "})
    assert whitespace_q.status_code == 422


def test_refusal_guardrail_when_no_relevant_chunks(api_client: TestClient) -> None:
    headers = _register_and_header(api_client, "refusal_tester@learnsphere.ai")

    res = api_client.post(
        "/api/query",
        headers=headers,
        json={"query": "Who won the 2011 Cricket World Cup?"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["refused"] is True
    assert body["citations"] == []
    assert "not" in body["answer"].lower()


def test_oversize_pdf_returns_413_and_too_many_pages_returns_400(
    api_client: TestClient,
    monkeypatch,
) -> None:
    from app.config import Settings

    defaults = Settings()
    assert defaults.max_upload_mb == 25
    assert defaults.max_pdf_pages == 150

    headers = _register_and_header(api_client, "limits_tester@learnsphere.ai")

    # 1. Oversize PDF -> 413 when > max_upload_mb
    monkeypatch.setattr(
        "app.api.ingest.get_settings",
        lambda: Settings(max_upload_mb=1, max_pdf_pages=150),
    )
    oversize_bytes = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 64))
    oversize_res = api_client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("huge.pdf", oversize_bytes, "application/pdf")},
    )
    assert oversize_res.status_code == 413
    assert "1 MB" in oversize_res.json()["detail"]

    # 2. Too many pages -> 400 when > max_pdf_pages
    monkeypatch.setattr(
        "app.api.ingest.get_settings",
        lambda: Settings(max_upload_mb=25, max_pdf_pages=2),
    )
    doc = pymupdf.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1} content.")
    three_page_pdf = doc.tobytes()
    doc.close()

    too_many_pages_res = api_client.post(
        "/api/ingest/pdf",
        headers=headers,
        files={"file": ("three_pages.pdf", three_page_pdf, "application/pdf")},
    )
    assert too_many_pages_res.status_code == 400
    assert "3 pages" in too_many_pages_res.json()["detail"]

    # 3. YouTube URL over 200 chars -> 422
    long_yt = api_client.post(
        "/api/ingest/youtube",
        headers=headers,
        json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&extra=" + ("x" * 180)},
    )
    assert long_yt.status_code == 422

