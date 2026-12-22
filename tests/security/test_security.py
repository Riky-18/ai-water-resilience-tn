"""Security tests: RBAC, auth, password policy, token rotation/reuse, integrity, rate limit."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
import pytest

from backend.app.config import get_settings
from backend.app.security.integrity import ModelIntegrityError, verify_sha256
from tests.conftest import login_token


def test_public_register_creates_general_only_and_rejects_extra_fields(test_ctx):
    client, _ = test_ctx

    # Attempting to inject role="Admin" must be rejected by extra='forbid'
    r_esc = client.post(
        "/api/v1/auth/register",
        json={"email": "newuser@example.com", "password": "VeryStrongPassword!123", "role": "Admin"},
    )
    assert r_esc.status_code == 422

    # Short password rejected (<12 chars)
    r_short = client.post(
        "/api/v1/auth/register",
        json={"email": "short@example.com", "password": "short"},
    )
    assert r_short.status_code == 422

    # Valid registration always gets General role
    r_ok = client.post(
        "/api/v1/auth/register",
        json={"email": "newuser@example.com", "password": "VeryStrongPassword!123"},
    )
    assert r_ok.status_code == 201
    assert r_ok.json()["role"] == "General"
    assert "password" not in r_ok.text.lower()


def test_rbac_enforcement_across_roles(test_ctx):
    client, pw = test_ctx
    gen_tok = login_token(client, "general@example.com", pw)["access_token"]
    auth_tok = login_token(client, "authority@example.com", pw)["access_token"]
    adm_tok = login_token(client, "admin@example.com", pw)["access_token"]

    # General cannot read audit, availability, or demand
    assert client.get("/api/v1/admin/audit", headers={"Authorization": f"Bearer {gen_tok}"}).status_code == 403
    assert client.post("/api/v1/predict/availability", json={"system_id": "Mettur", "horizon_days": 7}, headers={"Authorization": f"Bearer {gen_tok}"}).status_code == 403
    assert client.post("/api/v1/predict/demand", json={"zone_id": "istanbul_proxy"}, headers={"Authorization": f"Bearer {gen_tok}"}).status_code == 403

    # Water Authority cannot read audit
    assert client.get("/api/v1/admin/audit", headers={"Authorization": f"Bearer {auth_tok}"}).status_code == 403

    # Admin can read audit
    r_audit = client.get("/api/v1/admin/audit", headers={"Authorization": f"Bearer {adm_tok}"})
    assert r_audit.status_code == 200
    assert len(r_audit.json()) >= 1


def test_invalid_and_expired_jwt_rejected(test_ctx):
    client, _ = test_ctx
    settings = get_settings()

    # Unauthenticated
    assert client.get("/api/v1/districts").status_code == 401

    # Tampered token
    assert client.get("/api/v1/districts", headers={"Authorization": "Bearer not.a.real.jwt"}).status_code == 401

    # Expired token
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    expired_jwt = jwt.encode(
        {
            "sub": "1",
            "jti": "expired-jti",
            "iat": int(past.timestamp()) - 60,
            "exp": int(past.timestamp()),
            "iss": settings.JWT_ISSUER,
            "aud": settings.JWT_AUDIENCE,
        },
        settings.JWT_SECRET,
        algorithm=settings.JWT_ALGORITHM,
    )
    assert client.get("/api/v1/districts", headers={"Authorization": f"Bearer {expired_jwt}"}).status_code == 401


def test_refresh_rotation_reuse_revokes_family_and_logout(test_ctx):
    client, pw = test_ctx
    toks1 = login_token(client, "general@example.com", pw)
    rt1 = toks1["refresh_token"]

    # Rotate rt1 -> rt2
    r_rot = client.post("/api/v1/auth/refresh", json={"refresh_token": rt1})
    assert r_rot.status_code == 200
    rt2 = r_rot.json()["refresh_token"]
    assert rt2 != rt1

    # Reuse old rt1 -> 401 and revokes entire family including rt2!
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": rt1}).status_code == 401
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": rt2}).status_code == 401

    # Fresh login then logout revokes refresh token
    toks3 = login_token(client, "general@example.com", pw)
    r_out = client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": toks3["refresh_token"]},
        headers={"Authorization": f"Bearer {toks3['access_token']}"},
    )
    assert r_out.status_code == 200
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": toks3["refresh_token"]}).status_code == 401


def test_model_sha256_mismatch_raises(tmp_path: Path):
    fake_model = tmp_path / "tampered.json"
    fake_model.write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ModelIntegrityError):
        verify_sha256(fake_model, "0" * 64)


def test_login_rate_limit_returns_429(test_ctx):
    client, _ = test_ctx
    statuses = []
    for _ in range(7):
        r = client.post("/api/v1/auth/login", json={"email": "nobody@example.com", "password": "wrong"})
        statuses.append(r.status_code)
    assert 429 in statuses
