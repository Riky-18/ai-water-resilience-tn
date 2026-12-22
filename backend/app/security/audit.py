"""Append-only audit logging helper (never logs passwords or tokens)."""

from __future__ import annotations

from fastapi import Request
from sqlalchemy.orm import Session

from backend.app.database.models import AuditLog


def log_audit(
    db: Session,
    *,
    action: str,
    result: str,
    request: Request | None = None,
    user_id: int | None = None,
    target: str | None = None,
    detail: str | None = None,
) -> None:
    ip = None
    request_id = None
    if request is not None:
        ip = request.client.host if request.client else None
        request_id = getattr(request.state, "request_id", None)

    entry = AuditLog(
        user_id=user_id,
        action=action,
        target=target,
        result=result,
        ip=ip,
        request_id=request_id,
        detail=detail,
    )
    db.add(entry)
    db.commit()
