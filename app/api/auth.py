"""Authentication routes: register, login, isolated demo account, cleanup, and profile."""

from __future__ import annotations

import logging
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from app.auth.rate_limit import rate_limit_by_ip
from app.auth.security import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.config import get_settings
from app.db.database import get_db
from app.db.models import Documents, Users
from app.dependencies import get_embedder, get_vector_store
from app.ingestion.chunker import chunk_segments
from app.ingestion.pdf_parser import parse_pdf
from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import QdrantVectorStore

router = APIRouter(prefix="/auth", tags=["auth"])
logger = logging.getLogger(__name__)

DEMO_EMAIL_DOMAIN = "demo.learnsphere.ai"
_SAMPLE_PDF_PATH = (
    Path(__file__).resolve().parents[2]
    / "evals"
    / "sample_corpus"
    / "ml_systems_notes.pdf"
)


class AuthCredentialsRequest(BaseModel):
    """Email and password payload for registration and login."""

    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class AuthUserSummary(BaseModel):
    """Public user summary returned alongside JWT tokens."""

    id: int
    email: EmailStr


class AuthTokenResponse(BaseModel):
    """JWT access token response contract."""

    access_token: str
    token_type: str = "bearer"
    user: AuthUserSummary


class UserProfileResponse(BaseModel):
    """Authenticated user profile returned by `GET /api/auth/me`."""

    id: int
    email: EmailStr
    is_active: bool
    created_at: datetime


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _build_token_response(user: Users) -> AuthTokenResponse:
    token = create_access_token(user_id=user.id, email=user.email)
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        user=AuthUserSummary(id=user.id, email=user.email),
    )


def _seed_demo_sample_pdf(
    user: Users,
    db: Session,
    vector_store: QdrantVectorStore,
    embedder: Embedder,
) -> None:
    """Best-effort ingest of the 10-page sample PDF for a fresh demo account."""
    try:
        sample_path = _SAMPLE_PDF_PATH
        if not sample_path.exists():
            from evals.build_sample_pdf import build_pdf

            build_pdf(sample_path)

        source_id = uuid.uuid4().hex
        segments = parse_pdf(
            sample_path,
            source_id=source_id,
            source_name=sample_path.name,
        )
        chunks = chunk_segments(segments)
        embeddings = embedder.embed_texts([c.text for c in chunks])
        indexed = vector_store.upsert_chunks(
            user_id=user.id,
            chunks=chunks,
            embeddings=embeddings,
        )
        db.add(
            Documents(
                user_id=user.id,
                source_id=source_id,
                source_name=sample_path.name,
                source_type="pdf",
                source_uri=sample_path.name,
                chunk_count=indexed,
            )
        )
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning("Best-effort demo sample seeding failed for user %s: %s", user.id, exc)


def cleanup_expired_demo_users(
    db: Session,
    vector_store: QdrantVectorStore,
    *,
    ttl_hours: int | None = None,
    now: datetime | None = None,
) -> int:
    """Delete expired throwaway demo accounts and their Qdrant vectors. Never raises."""
    deleted = 0
    try:
        settings = get_settings()
        effective_ttl = ttl_hours if ttl_hours is not None else settings.demo_ttl_hours
        current_time = now or datetime.now(timezone.utc)
        cutoff = current_time - timedelta(hours=max(1, effective_ttl))

        demo_users = (
            db.query(Users)
            .filter(Users.email.like(f"%@{DEMO_EMAIL_DOMAIN}"))
            .all()
        )
        for user in demo_users:
            if _ensure_utc(user.created_at) >= cutoff:
                continue
            try:
                vector_store.delete_user_chunks(user.id)
            except Exception as exc:
                logger.warning(
                    "Failed deleting Qdrant vectors during demo cleanup for user %s: %s",
                    user.id,
                    exc,
                )
            db.delete(user)
            deleted += 1

        if deleted > 0:
            db.commit()
        else:
            db.rollback()
        logger.info("Demo user cleanup finished: removed %d expired demo account(s).", deleted)
        return deleted
    except Exception as exc:
        try:
            db.rollback()
        except Exception:
            pass
        logger.warning("Demo user cleanup failed (non-fatal): %s", exc)
        return deleted


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_by_ip("auth_register", lambda s: s.rate_limit_auth_per_hour, 3600.0))],
)
def register(payload: AuthCredentialsRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    """Register a new user with Argon2-hashed password and return a Bearer JWT."""
    normalized_email = payload.email.lower()
    existing = db.query(Users).filter(Users.email == normalized_email).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = Users(
        email=normalized_email,
        hashed_password=hash_password(payload.password),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _build_token_response(user)


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    dependencies=[Depends(rate_limit_by_ip("auth_login", lambda s: s.rate_limit_auth_per_hour, 3600.0))],
)
def login(payload: AuthCredentialsRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    """Authenticate an existing user and return a Bearer JWT."""
    normalized_email = payload.email.lower()
    user = db.query(Users).filter(Users.email == normalized_email).first()
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _build_token_response(user)


@router.post(
    "/demo",
    response_model=AuthTokenResponse,
    dependencies=[Depends(rate_limit_by_ip("auth_demo", lambda s: s.rate_limit_demo_per_hour, 3600.0))],
)
def demo_login(
    request: Request,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Provision an isolated throwaway demo account with optional sample PDF seeding."""
    demo_email = f"demo-{secrets.token_hex(4)}@{DEMO_EMAIL_DOMAIN}"
    demo_password = secrets.token_urlsafe(24)
    user = Users(
        email=demo_email,
        hashed_password=hash_password(demo_password),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    settings = get_settings()
    if settings.demo_seed_sample:
        try:
            vs_factory = request.app.dependency_overrides.get(get_vector_store, get_vector_store)
            emb_factory = request.app.dependency_overrides.get(get_embedder, get_embedder)
            _seed_demo_sample_pdf(user, db, vs_factory(), emb_factory())
        except Exception as exc:
            logger.warning("Best-effort demo sample seeding skipped for user %s: %s", user.id, exc)

    return _build_token_response(user)


@router.get("/me", response_model=UserProfileResponse)
def get_me(current_user: Users = Depends(get_current_user)) -> UserProfileResponse:
    """Return the authenticated user's profile."""
    return UserProfileResponse(
        id=current_user.id,
        email=current_user.email,
        is_active=current_user.is_active,
        created_at=current_user.created_at,
    )
