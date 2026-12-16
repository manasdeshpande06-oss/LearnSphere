"""Pytest suite for Phase 2 production config guards, pgvector readiness, and JWT email checks."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import jwt
import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.db.database import get_db, init_db
from app.dependencies import get_embedder, get_reranker, get_vector_store
from app.ingestion.schemas import DocumentChunk
from app.main import create_app, validate_production_settings
from app.retrieval.vector_store import PgVectorStore


def test_production_guards_raise_only_in_production() -> None:
    dev_settings = Settings(app_env="development")
    validate_production_settings(dev_settings)  # Should not raise in dev

    base_prod = dict(
        app_env="production",
        gemini_api_key="live-key",
        jwt_secret="x" * 40,
        database_url="postgresql://user:pass@neon.tech:5432/learnsphere",
        cors_origins=["https://learnsphere.vercel.app"],
    )
    validate_production_settings(Settings(**base_prod))

    for bad_override in (
        {"jwt_secret": "change-me-use-a-32-byte-secret-key"},
        {"jwt_secret": "too-short-secret"},
        {"gemini_api_key": ""},
        {"database_url": "sqlite:///./learnsphere.db"},
        {"cors_origins": []},
    ):
        with pytest.raises(RuntimeError, match="Invalid production configuration"):
            validate_production_settings(Settings(**{**base_prod, **bad_override}))


def test_cors_origins_parser_and_production_app_cors(monkeypatch) -> None:
    s_csv = Settings(cors_origins=" https://app.vercel.app/ , https://preview.vercel.app ")
    assert s_csv.cors_origins == ["https://app.vercel.app", "https://preview.vercel.app"]

    s_json = Settings(cors_origins='["https://one.vercel.app/", "https://two.vercel.app"]')
    assert s_json.cors_origins == ["https://one.vercel.app", "https://two.vercel.app"]

    s_empty = Settings(cors_origins="")
    assert s_empty.cors_origins == []

    prod_settings = Settings(
        app_env="production",
        gemini_api_key="live-key",
        jwt_secret="x" * 40,
        database_url="postgresql://user:pass@neon.tech:5432/learnsphere",
        cors_origins=["https://prod.vercel.app"],
    )
    monkeypatch.setattr("app.main.get_settings", lambda: prod_settings)
    prod_app = create_app()
    cors_mw = [m for m in prod_app.user_middleware if m.cls is CORSMiddleware][0]
    assert cors_mw.kwargs["allow_origins"] == ["https://prod.vercel.app"]
    assert "http://localhost:5173" not in cors_mw.kwargs["allow_origins"]


def test_pgvector_coexists_safely_across_dimensions_in_production() -> None:
    store = PgVectorStore(
        location=":memory:",
        app_env="production",
    )
    chunk_prod = DocumentChunk(
        chunk_id="p1:0",
        source_id="s1",
        source_name="notes.pdf",
        source_type="pdf",
        chunk_index=0,
        text="Protected production vector.",
        token_count=3,
        page_number=1,
    )
    chunk_other = DocumentChunk(
        chunk_id="p2:0",
        source_id="s2",
        source_name="other.pdf",
        source_type="pdf",
        chunk_index=0,
        text="Other dimension vector.",
        token_count=3,
        page_number=1,
    )
    store.upsert_chunks(1, [chunk_prod], [[0.1] * 384])
    store.upsert_chunks(2, [chunk_other], [[0.2] * 3072])

    # Existing tenant vectors remain intact and isolated by dimension
    hits = store.search_dense(1, [0.1] * 384, top_k=5)
    assert len(hits) == 1
    assert hits[0].chunk_id == "p1:0"


def test_health_ready_returns_200_healthy_and_degraded(tmp_path) -> None:
    db_path = tmp_path / "ready.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    app = create_app()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    store = PgVectorStore(location=":memory:")
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: SimpleNamespace(_model=object())
    app.dependency_overrides[get_reranker] = lambda: SimpleNamespace(_ranker=None)

    with TestClient(app) as client:
        ok_res = client.get("/health/ready")
        assert ok_res.status_code == 200
        ok_body = ok_res.json()
        assert ok_body["status"] == "ready"
        assert ok_body["db"] == "ok"
        assert ok_body["pgvector"] == "ok"
        assert ok_body["embedder_loaded"] is True
        assert ok_body["reranker_loaded"] is False
        assert ok_body["rss_mb"] is None or isinstance(ok_body["rss_mb"], float)

        # Simulate broken DB and pgvector -> still 200 degraded, never 500
        def broken_db():
            raise RuntimeError("db down")
            yield  # pragma: no cover

        app.dependency_overrides[get_db] = broken_db
        app.dependency_overrides[get_vector_store] = lambda: (_ for _ in ()).throw(
            RuntimeError("pgvector down")
        )
        deg_res = client.get("/health/ready")
        assert deg_res.status_code == 200
        deg_body = deg_res.json()
        assert deg_body["status"] == "degraded"
        assert deg_body["db"].startswith("error:")
        assert deg_body["pgvector"].startswith("error:")

    app.dependency_overrides.clear()
    engine.dispose()


def test_jwt_email_mismatch_returns_401(tmp_path) -> None:
    db_path = tmp_path / "jwt_email.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    app = create_app()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "legit@learnsphere.ai", "password": "secure-password-123"},
        )
        assert reg.status_code == 201
        user_id = reg.json()["user"]["id"]

        settings = Settings()
        spoofed_token = jwt.encode(
            {"sub": str(user_id), "email": "other@learnsphere.ai"},
            settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
        res = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {spoofed_token}"},
        )
        assert res.status_code == 401

    app.dependency_overrides.clear()
    engine.dispose()

