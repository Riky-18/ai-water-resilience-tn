"""SQLAlchemy engine/session factory and database seeding."""

from __future__ import annotations

import csv
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.config import get_settings
from backend.app.database.models import Base, District, Role

ROLE_NAMES = ("General", "Water Authority", "Admin")

_engine = None
_SessionLocal = None


def build_engine(database_url: str):
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        _engine = build_engine(settings.DATABASE_URL)
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, future=True)
    return _engine


def reset_engine(database_url: str | None = None):
    """Helper used by tests to switch DATABASE_URL cleanly."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    url = database_url or get_settings().DATABASE_URL
    _engine = build_engine(url)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, future=True)
    return _engine


def get_db() -> Generator[Session, None, None]:
    get_engine()
    assert _SessionLocal is not None
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


def seed_reference_data(db: Session, districts_csv: Path | None = None) -> None:
    existing_roles = {r.name for r in db.scalars(select(Role)).all()}
    for name in ROLE_NAMES:
        if name not in existing_roles:
            db.add(Role(name=name))
    db.commit()

    csv_path = districts_csv or get_settings().districts_csv_path
    if csv_path.exists():
        existing_ids = set(db.scalars(select(District.id)).all())
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                did = row["district_id"].strip()
                if did not in existing_ids:
                    db.add(
                        District(
                            id=did,
                            name=row["name"].strip(),
                            headquarters=row["headquarters"].strip(),
                            latitude=float(row["latitude"]),
                            longitude=float(row["longitude"]),
                        )
                    )
        db.commit()


def init_db(districts_csv: Path | None = None) -> None:
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    assert _SessionLocal is not None
    with _SessionLocal() as db:
        seed_reference_data(db, districts_csv=districts_csv)
