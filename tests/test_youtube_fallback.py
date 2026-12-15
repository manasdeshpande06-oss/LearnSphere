"""Unit tests for the 2-Tier YouTube ingestion fallback (captions + Gemini video)."""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled

from app.cache.query_cache import QueryCache
from app.config import Settings
from app.db.database import get_db, init_db
from app.dependencies import get_embedder, get_query_cache, get_vector_store
from app.ingestion.chunker import chunk_segments
from app.ingestion.youtube_parser import normalize_youtube_url, parse_youtube
from app.main import create_app
from app.retrieval.hybrid_search import tokenize_for_bm25
from app.retrieval.vector_store import QdrantVectorStore


class YTFallbackEmbedder:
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


def test_normalize_youtube_url() -> None:
    vid, canonical = normalize_youtube_url("https://youtu.be/dQw4w9WgXcQ?t=42")
    assert vid == "dQw4w9WgXcQ"
    assert canonical == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_tier1_captions_succeed_without_calling_tier2(caplog) -> None:
    fake_snippets = [
        SimpleNamespace(text="Gradient descent steps opposite the gradient.", start=15.0),
        SimpleNamespace(text="AdamW decouples weight decay cleanly.", start=95.0),
    ]
    cfg = Settings(gemini_api_key="fake-key", llm_model="gemini-test")

    with caplog.at_level(logging.INFO):
        with (
            patch("app.ingestion.youtube_parser.YouTubeTranscriptApi") as mock_api_cls,
            patch("app.ingestion.youtube_parser._transcribe_youtube_with_gemini") as mock_tier2,
        ):
            mock_api_cls.return_value.fetch.return_value = fake_snippets
            segments = parse_youtube(
                "https://youtu.be/dQw4w9WgXcQ?t=10",
                source_id="yt_t1",
                settings=cfg,
            )

    assert len(segments) == 2
    assert segments[0].ingestion_method == "captions"
    assert segments[0].start_sec == 15.0
    assert mock_tier2.call_count == 0
    chunks = chunk_segments(segments)
    assert chunks[0].ingestion_method == "captions"
    assert "Tier 1 (captions)" in caplog.text


def test_tier2_gemini_fallback_parses_timestamps_after_transcript_disabled(
    tmp_path, caplog
) -> None:
    cfg = Settings(gemini_api_key="fake-key", llm_model="gemini-3.8-flash")
    captured_contents = []
    attempt_counter = {"count": 0}

    def fake_generate_content(*, model, contents):
        attempt_counter["count"] += 1
        captured_contents.append(contents)
        if attempt_counter["count"] == 1:
            raise RuntimeError("400 INVALID_ARGUMENT temporary YouTube fetch error")
        return SimpleNamespace(
            text=(
                "[00:12] Introduction: Diagram shows Transformer encoder-decoder attention.\n"
                "[04:15] Scaled dot-product attention divides Q*K^T by sqrt(d_k) before softmax.\n"
                "[01:02:05] Closing summary on Multi-Head Attention."
            )
        )

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))

    with caplog.at_level(logging.INFO):
        with (
            patch("app.ingestion.youtube_parser.YouTubeTranscriptApi") as mock_api_cls,
            patch("google.genai.Client", return_value=fake_client),
        ):
            mock_api_cls.return_value.fetch.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")
            mock_api_cls.return_value.list.side_effect = NoTranscriptFound(
                "dQw4w9WgXcQ", ["en"], {}
            )
            segments = parse_youtube(
                "https://youtu.be/dQw4w9WgXcQ",
                source_id="yt_t2",
                settings=cfg,
                retry_delay_sec=0.0,
            )

    # Retried once after transient 400 INVALID_ARGUMENT and succeeded on attempt 2
    assert attempt_counter["count"] == 2
    # Video FileData part MUST come before the text prompt part
    parts = captured_contents[0].parts
    assert parts[0].file_data.file_uri == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert parts[1].text

    assert len(segments) == 3
    assert segments[0].start_sec == 12.0
    assert segments[1].start_sec == 255.0
    assert segments[2].start_sec == 3725.0
    assert all(seg.ingestion_method == "gemini_video" for seg in segments)
    assert "Tier 2 (gemini_video)" in caplog.text

    # Verify chunking + Qdrant upsert preserves ingestion_method metadata
    chunks = chunk_segments(segments)
    assert chunks[0].citation_label == "[dQw4w9WgXcQ.yt, 00:12]"
    assert chunks[0].ingestion_method == "gemini_video"

    db_path = tmp_path / "yt_fallback.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    store = QdrantVectorStore(location=":memory:", collection_name="yt_fallback_chunks")
    embedder = YTFallbackEmbedder()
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
    app.dependency_overrides[get_query_cache] = lambda: QueryCache()

    attempt_counter["count"] = 1  # Next call succeeds immediately
    with TestClient(app) as client:
        token = client.post("/api/auth/demo").json()["access_token"]
        with (
            patch("app.ingestion.youtube_parser.YouTubeTranscriptApi") as mock_api_cls,
            patch("app.ingestion.youtube_parser.get_settings", return_value=cfg),
            patch("google.genai.Client", return_value=fake_client),
        ):
            mock_api_cls.return_value.fetch.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")
            mock_api_cls.return_value.list.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")
            res = client.post(
                "/api/ingest/youtube",
                headers={"Authorization": f"Bearer {token}"},
                json={"url": "https://youtu.be/dQw4w9WgXcQ"},
            )
            assert res.status_code == 201, res.text
            stored = store.get_chunks(user_id=1, source_id=res.json()["source_id"])
            assert len(stored) >= 1
            assert stored[0].ingestion_method == "gemini_video"

    app.dependency_overrides.clear()
    engine.dispose()


def test_both_tier1_and_tier2_fail_returns_actionable_error(tmp_path) -> None:
    # 1. Missing GEMINI_API_KEY
    no_key_cfg = Settings(gemini_api_key="", llm_model="gemini-3.8-flash")
    with patch("app.ingestion.youtube_parser.YouTubeTranscriptApi") as mock_api_cls:
        mock_api_cls.return_value.fetch.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")
        mock_api_cls.return_value.list.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")
        with pytest.raises(ValueError, match="GEMINI_API_KEY is not configured"):
            parse_youtube("https://youtu.be/dQw4w9WgXcQ", settings=no_key_cfg)

    # 2. Both Tier 1 and Tier 2 fail -> POST /api/ingest/youtube returns clean 400
    cfg = Settings(gemini_api_key="fake-key", llm_model="gemini-3.8-flash")
    failing_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: (_ for _ in ()).throw(
                RuntimeError("PERMISSION_DENIED: private video")
            )
        )
    )

    db_path = tmp_path / "yt_fail.db"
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
    app.dependency_overrides[get_vector_store] = lambda: QdrantVectorStore(
        location=":memory:", collection_name="yt_fail"
    )
    app.dependency_overrides[get_embedder] = YTFallbackEmbedder

    with TestClient(app) as client:
        token = client.post("/api/auth/demo").json()["access_token"]
        with (
            patch("app.ingestion.youtube_parser.YouTubeTranscriptApi") as mock_api_cls,
            patch("app.ingestion.youtube_parser.get_settings", return_value=cfg),
            patch("google.genai.Client", return_value=failing_client),
        ):
            mock_api_cls.return_value.fetch.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")
            mock_api_cls.return_value.list.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")
            res = client.post(
                "/api/ingest/youtube",
                headers={"Authorization": f"Bearer {token}"},
                json={"url": "https://youtu.be/dQw4w9WgXcQ"},
            )
            assert res.status_code == 400
            assert "public" in res.json()["detail"].lower()

    app.dependency_overrides.clear()
    engine.dispose()

