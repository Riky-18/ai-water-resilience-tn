"""JWT access tokens (15 min) and hashed rotating refresh tokens."""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

import jwt

from backend.app.config import get_settings


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def hash_refresh_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_refresh_token() -> tuple[str, str, datetime]:
    """Return (raw_token, sha256_hash, expires_at)."""
    settings = get_settings()
    raw = secrets.token_urlsafe(48)
    expires = _now_utc() + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    return raw, hash_refresh_token(raw), expires


def generate_family_id() -> str:
    return secrets.token_hex(16)


def create_access_token(user_id: int, role_name: str) -> tuple[str, str, int]:
    """Return (jwt_str, jti, expires_in_seconds)."""
    settings = get_settings()
    now = _now_utc()
    exp_seconds = settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
    jti = secrets.token_hex(16)
    payload = {
        "sub": str(user_id),
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=exp_seconds)).timestamp()),
        "iss": settings.JWT_ISSUER,
        "aud": settings.JWT_AUDIENCE,
        "role": role_name,
    }
    token = jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)
    return token, jti, exp_seconds


def decode_access_token(token: str) -> dict:
    """Decode and strictly verify JWT with fixed algorithm, issuer, and audience."""
    settings = get_settings()
    return jwt.decode(
        token,
        settings.JWT_SECRET,
        algorithms=[settings.JWT_ALGORITHM],
        issuer=settings.JWT_ISSUER,
        audience=settings.JWT_AUDIENCE,
        options={"require": ["sub", "jti", "iat", "exp", "iss", "aud"]},
    )
