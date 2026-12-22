"""Shared fixtures for API and security tests (isolated temporary SQLite DB)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

os.environ["JWT_SECRET"] = "TEST_SECRET_KEY_AT_LEAST_32_BYTES_LONG_FOR_UNIT_TESTS"
os.environ["ENV"] = "test"

from backend.app.auth.passwords import hash_password
from backend.app.database import session as db_session
from backend.app.database.models import Role, User
from backend.app.main import create_app
from backend.app.security.rate_limit import limiter


@pytest.fixture()
def test_ctx(tmp_path: Path):
    db_file = tmp_path / "test_water.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    db_session.reset_engine(db_url)
    db_session.init_db()
    limiter.reset()

    app = create_app()

    # Seed General, Water Authority, and Admin accounts directly in temp DB
    pw = "StrongPass!12345"
    pw_hash = hash_password(pw)
    db = next(db_session.get_db())
    try:
        roles = {r.name: r.id for r in db.scalars(select(Role)).all()}
        for email, role_name in (
            ("general@example.com", "General"),
            ("authority@example.com", "Water Authority"),
            ("admin@example.com", "Admin"),
        ):
            db.add(User(email=email, password_hash=pw_hash, role_id=roles[role_name], active=True))
        db.commit()
    finally:
        db.close()

    with TestClient(app) as client:
        yield client, pw


def login_token(client: TestClient, email: str, password: str) -> dict:
    r = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()
