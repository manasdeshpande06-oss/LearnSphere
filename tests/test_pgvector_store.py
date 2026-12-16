"""Tests for PostgreSQL + pgvector ORM setup, cosine distance SQL compilation, and source aliases."""

from __future__ import annotations

from contextlib import contextmanager

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import sessionmaker

from app.db.database import get_db, init_db
from app.db.models import DocumentChunks
from app.dependencies import get_embedder, get_vector_store
from app.ingestion.schemas import DocumentChunk
from app.main import create_app
from app.retrieval.vector_store import PgVectorStore


def test_init_db_enables_pgvector_extension_on_postgresql() -> None:
    executed_sql: list[str] = []

    class FakeConnection:
        def execute(self, stmt):
            executed_sql.append(str(stmt))

    class FakeDialect:
        name = "postgresql"

    class FakeEngine:
        dialect = FakeDialect()

        @contextmanager
        def begin(self):
            yield FakeConnection()

    # Intercept create_all so no real Postgres daemon is needed
    original_create_all = DocumentChunks.metadata.create_all
    DocumentChunks.metadata.create_all = lambda bind=None: None  # type: ignore[assignment]
    try:
        init_db(FakeEngine())  # type: ignore[arg-type]
    finally:
        DocumentChunks.metadata.create_all = original_create_all  # type: ignore[assignment]

    assert any("CREATE EXTENSION IF NOT EXISTS vector" in sql for sql in executed_sql)


def test_document_chunks_embedding_compiles_for_postgres_and_sqlite() -> None:
    pg = postgresql.dialect()
    sq = sqlite.dialect()

    assert DocumentChunks.embedding.type.compile(pg) == "VECTOR"
    assert DocumentChunks.embedding.type.compile(sq) == "TEXT"

    stmt = (
        select(
            DocumentChunks,
            DocumentChunks.embedding.cosine_distance([0.5, 0.5]).label("distance"),
        )
        .where(DocumentChunks.user_id == 1)
        .order_by("distance")
    )
    compiled_pg = str(stmt.compile(dialect=pg))
    assert "<=>" in compiled_pg
    assert "document_chunks" in compiled_pg


def test_pgvector_store_crud_isolation_and_sources_alias(tmp_path) -> None:
    db_path = tmp_path / "pgvector_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    store = PgVectorStore(engine=engine)
    chunk_a = DocumentChunk(
        chunk_id="s1:0",
        source_id="s1",
        source_name="notes.pdf",
        source_type="pdf",
        chunk_index=0,
        text="Attention is all you need.",
        token_count=6,
        page_number=1,
    )
    chunk_b = DocumentChunk(
        chunk_id="s1:1",
        source_id="s1",
        source_name="notes.pdf",
        source_type="pdf",
        chunk_index=1,
        text="Docker multi-stage builds shrink images.",
        token_count=6,
        page_number=2,
    )
    store.upsert_chunks(1, [chunk_a, chunk_b], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    hits = store.search_dense(1, [0.95, 0.05, 0.0], top_k=2)
    assert [h.chunk_id for h in hits] == ["s1:0", "s1:1"]
    assert hits[0].score > hits[1].score
    assert store.search_dense(2, [1.0, 0.0, 0.0], top_k=2) == []

    # Verify /api/sources and /api/documents aliases match /api/ingest/documents
    app = create_app()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: object()

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "pguser@learnsphere.ai", "password": "secure-password-123"},
        )
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        assert client.get("/api/ingest/documents", headers=headers).status_code == 200
        assert client.get("/api/documents", headers=headers).json() == []
        assert client.get("/api/sources", headers=headers).json() == []

    store.delete_user_chunks(1)
    assert store.get_chunks(1) == []
    app.dependency_overrides.clear()
    engine.dispose()
