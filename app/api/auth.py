"""Authentication routes: register, login, one-click demo account, and profile."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from app.auth.security import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.db.database import get_db
from app.db.models import Users

router = APIRouter(prefix="/auth", tags=["auth"])

DEMO_EMAIL = "demo@learnsphere.ai"
DEMO_PASSWORD = "demo-password-learnsphere"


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


def _build_token_response(user: Users) -> AuthTokenResponse:
    token = create_access_token(user_id=user.id, email=user.email)
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        user=AuthUserSummary(id=user.id, email=user.email),
    )


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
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


@router.post("/login", response_model=AuthTokenResponse)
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


@router.post("/demo", response_model=AuthTokenResponse)
def demo_login(db: Session = Depends(get_db)) -> AuthTokenResponse:
    """Idempotently provision and log in as the pre-seeded demo account."""
    user = db.query(Users).filter(Users.email == DEMO_EMAIL).first()
    if user is None:
        user = Users(
            email=DEMO_EMAIL,
            hashed_password=hash_password(DEMO_PASSWORD),
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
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

