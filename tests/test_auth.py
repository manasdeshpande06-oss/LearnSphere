"""Pytest suite for native JWT auth, Argon2 hashing, demo login, and protected routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.db.database import get_db, init_db
from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    db_path = tmp_path / "test_auth.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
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
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


def test_register_login_and_duplicate_conflict(client: TestClient) -> None:
    reg = client.post(
        "/api/auth/register",
        json={"email": "Alice@LearnSphere.ai", "password": "strong-password-123"},
    )
    assert reg.status_code == 201, reg.text
    data = reg.json()
    assert data["token_type"] == "bearer"
    assert data["user"]["email"] == "alice@learnsphere.ai"
    assert isinstance(data["access_token"], str) and len(data["access_token"]) > 20

    # Duplicate email returns 409 Conflict
    dup = client.post(
        "/api/auth/register",
        json={"email": "alice@learnsphere.ai", "password": "strong-password-123"},
    )
    assert dup.status_code == 409

    # Valid login succeeds
    login_ok = client.post(
        "/api/auth/login",
        json={"email": "alice@learnsphere.ai", "password": "strong-password-123"},
    )
    assert login_ok.status_code == 200
    assert login_ok.json()["user"]["email"] == "alice@learnsphere.ai"

    # Wrong password returns 401
    login_bad = client.post(
        "/api/auth/login",
        json={"email": "alice@learnsphere.ai", "password": "wrong-password"},
    )
    assert login_bad.status_code == 401


def test_demo_login_creates_isolated_users_and_grants_me_access(client: TestClient) -> None:
    first = client.post("/api/auth/demo")
    assert first.status_code == 200, first.text
    first_data = first.json()
    assert first_data["user"]["email"].startswith("demo-")
    assert first_data["user"]["email"].endswith("@demo.learnsphere.ai")

    second = client.post("/api/auth/demo")
    assert second.status_code == 200
    assert second.json()["user"]["id"] != first_data["user"]["id"]
    assert second.json()["user"]["email"] != first_data["user"]["email"]

    me = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {first_data['access_token']}"},
    )
    assert me.status_code == 200
    profile = me.json()
    assert profile["email"] == first_data["user"]["email"]
    assert profile["is_active"] is True


def test_invalid_and_missing_tokens_return_401(client: TestClient) -> None:
    # Missing Authorization header
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/ingest/documents").status_code == 401
    assert client.post("/api/query", json={"query": "hello"}).status_code == 401
    assert client.post("/api/recall/generate", json={"source_id": "abc"}).status_code == 401

    # Malformed token
    assert (
        client.get(
            "/api/auth/me",
            headers={"Authorization": "Bearer invalid.jwt.token"},
        ).status_code
        == 401
    )

    # Expired token
    settings = get_settings()
    expired_token = jwt.encode(
        {
            "sub": "1",
            "email": "expired@learnsphere.ai",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    assert (
        client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {expired_token}"},
        ).status_code
        == 401
    )


def test_protected_documents_route_with_valid_token(client: TestClient) -> None:
    demo = client.post("/api/auth/demo").json()
    docs_res = client.get(
        "/api/ingest/documents",
        headers={"Authorization": f"Bearer {demo['access_token']}"},
    )
    assert docs_res.status_code == 200
    assert docs_res.json() == []

