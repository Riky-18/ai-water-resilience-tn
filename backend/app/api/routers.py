"""API routes implementing Section 9.1 (dataset upload skipped for MVP)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select, update
from sqlalchemy.orm import Session, joinedload

from backend.app.auth.passwords import hash_password, validate_password_strength, verify_password
from backend.app.auth.rbac import require_admin, require_authority, require_general
from backend.app.auth.tokens import (
    create_access_token,
    generate_family_id,
    generate_refresh_token,
    hash_refresh_token,
)
from backend.app.database.models import AuditLog, District, Prediction, RefreshToken, Role, User
from backend.app.database.session import get_db
from backend.app.schemas.api_schemas import (
    AuditLogOut,
    AvailabilityPredictRequest,
    DemandPredictRequest,
    DistrictOut,
    DroughtPredictRequest,
    LoginRequest,
    LogoutRequest,
    PredictionResponse,
    RainfallPredictRequest,
    RefreshRequest,
    RegisterRequest,
    TokenResponse,
    UserSummary,
)
from backend.app.security.audit import log_audit
from backend.app.security.integrity import ModelIntegrityError
from backend.app.security.rate_limit import limiter
from backend.app.services.prediction import (
    NotFoundDomainError,
    compute_inputs_hash,
    get_model_service,
)

health_router = APIRouter(tags=["health"])
api_router = APIRouter(prefix="/api/v1")


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@health_router.get("/health")
def health_check():
    return {"status": "ok"}


@api_router.post("/auth/register", response_model=UserSummary, status_code=status.HTTP_201_CREATED, tags=["auth"])
def register(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    try:
        validate_password_strength(payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    existing = db.scalar(select(User).where(User.email == email))
    if existing is not None:
        log_audit(db, action="auth.register", target=email, result="denied", request=request, detail="duplicate_email")
        raise HTTPException(status_code=409, detail="Email is already registered")

    # Public registration ALWAYS creates General role only (Section 8.1)
    general_role = db.scalar(select(Role).where(Role.name == "General"))
    if general_role is None:
        raise HTTPException(status_code=500, detail="Role configuration missing")

    user = User(
        email=email,
        password_hash=hash_password(payload.password),
        role_id=general_role.id,
        active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    log_audit(db, action="auth.register", user_id=user.id, target=email, result="ok", request=request)
    return UserSummary(id=user.id, email=user.email, role="General", active=user.active)


@api_router.post("/auth/login", response_model=TokenResponse, tags=["auth"])
@limiter.limit("5/minute")
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    user = db.scalar(select(User).options(joinedload(User.role)).where(User.email == email))
    if user is None or not user.active or not verify_password(payload.password, user.password_hash):
        log_audit(db, action="auth.login", target=email, result="denied", request=request, detail="invalid_credentials")
        # Generic error message (Section 8.1)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    access_token, _, exp_s = create_access_token(user.id, user.role.name)
    raw_refresh, refresh_hash, expires_at = generate_refresh_token()
    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=refresh_hash,
            family_id=generate_family_id(),
            expires_at=expires_at,
        )
    )
    db.commit()
    log_audit(db, action="auth.login", user_id=user.id, target=email, result="ok", request=request)
    return TokenResponse(
        access_token=access_token,
        refresh_token=raw_refresh,
        expires_in=exp_s,
        role=user.role.name,
    )


@api_router.post("/auth/refresh", response_model=TokenResponse, tags=["auth"])
def refresh(payload: RefreshRequest, request: Request, db: Session = Depends(get_db)):
    token_hash = hash_refresh_token(payload.refresh_token)
    rt = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == token_hash))
    now = datetime.now(timezone.utc)

    if rt is None:
        log_audit(db, action="auth.refresh", result="denied", request=request, detail="unknown_token")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    # Reuse of an already-revoked token -> revoke the entire token family (Section 8.1)
    if rt.revoked_at is not None:
        db.execute(
            update(RefreshToken)
            .where(RefreshToken.family_id == rt.family_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        db.commit()
        log_audit(
            db,
            action="auth.refresh",
            user_id=rt.user_id,
            result="denied",
            request=request,
            detail="refresh_reuse_family_revoked",
        )
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    if _as_utc(rt.expires_at) <= now:
        rt.revoked_at = now
        db.commit()
        log_audit(db, action="auth.refresh", user_id=rt.user_id, result="denied", request=request, detail="expired")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token expired")

    user = db.scalar(select(User).options(joinedload(User.role)).where(User.id == rt.user_id))
    if user is None or not user.active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account inactive")

    # Rotate refresh token
    rt.revoked_at = now
    new_raw, new_hash, new_exp = generate_refresh_token()
    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=new_hash,
            family_id=rt.family_id,
            expires_at=new_exp,
        )
    )
    access_token, _, exp_s = create_access_token(user.id, user.role.name)
    db.commit()
    log_audit(db, action="auth.refresh", user_id=user.id, result="ok", request=request)
    return TokenResponse(
        access_token=access_token,
        refresh_token=new_raw,
        expires_in=exp_s,
        role=user.role.name,
    )


@api_router.post("/auth/logout", tags=["auth"])
def logout(
    payload: LogoutRequest,
    request: Request,
    user: User = Depends(require_general),
    db: Session = Depends(get_db),
):
    now = datetime.now(timezone.utc)
    if payload.refresh_token:
        th = hash_refresh_token(payload.refresh_token)
        rt = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == th, RefreshToken.user_id == user.id))
        if rt is not None and rt.revoked_at is None:
            rt.revoked_at = now
    else:
        db.execute(
            update(RefreshToken)
            .where(RefreshToken.user_id == user.id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now)
        )
    db.commit()
    log_audit(db, action="auth.logout", user_id=user.id, result="ok", request=request)
    return {"status": "logged_out"}


@api_router.get("/districts", response_model=list[DistrictOut], tags=["reference"])
def list_districts(user: User = Depends(require_general), db: Session = Depends(get_db)):
    rows = db.scalars(select(District).order_by(District.id)).all()
    return [
        DistrictOut(
            id=r.id,
            name=r.name,
            headquarters=r.headquarters,
            latitude=r.latitude,
            longitude=r.longitude,
        )
        for r in rows
    ]


def _save_prediction(db: Session, user: User, payload_dict: dict, result: dict) -> None:
    db.add(
        Prediction(
            module=result["module"],
            model_version=result["model_version"],
            location_id=result["location_id"],
            target_date=result["target_date"],
            result_json=result,
            inputs_hash=compute_inputs_hash(payload_dict),
            created_by=user.id,
        )
    )
    db.commit()


@api_router.post("/predict/rainfall", response_model=PredictionResponse, tags=["predictions"])
@limiter.limit("30/minute")
def predict_rainfall(
    payload: RainfallPredictRequest,
    request: Request,
    user: User = Depends(require_general),
    db: Session = Depends(get_db),
):
    district = db.get(District, payload.district_id)
    if district is None:
        raise HTTPException(status_code=404, detail="District not found")
    try:
        result = get_model_service().predict_rainfall(payload.district_id, payload.target_month)
    except NotFoundDomainError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ModelIntegrityError:
        log_audit(db, action="predict.rainfall", user_id=user.id, target=payload.district_id, result="error", request=request, detail="integrity_failure")
        raise HTTPException(status_code=500, detail="Model integrity verification failed")

    _save_prediction(db, user, payload.model_dump(), result)
    log_audit(db, action="predict.rainfall", user_id=user.id, target=payload.district_id, result="ok", request=request)
    return PredictionResponse(**result)


@api_router.post("/predict/drought", response_model=PredictionResponse, tags=["predictions"])
@limiter.limit("30/minute")
def predict_drought(
    payload: DroughtPredictRequest,
    request: Request,
    user: User = Depends(require_general),
    db: Session = Depends(get_db),
):
    district = db.get(District, payload.district_id)
    if district is None:
        raise HTTPException(status_code=404, detail="District not found")
    try:
        result = get_model_service().predict_drought(payload.district_id, payload.as_of)
    except NotFoundDomainError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ModelIntegrityError:
        log_audit(db, action="predict.drought", user_id=user.id, target=payload.district_id, result="error", request=request, detail="integrity_failure")
        raise HTTPException(status_code=500, detail="Model integrity verification failed")

    _save_prediction(db, user, payload.model_dump(), result)
    log_audit(db, action="predict.drought", user_id=user.id, target=payload.district_id, result="ok", request=request)
    return PredictionResponse(**result)


@api_router.post("/predict/availability", response_model=PredictionResponse, tags=["predictions"])
@limiter.limit("30/minute")
def predict_availability(
    payload: AvailabilityPredictRequest,
    request: Request,
    user: User = Depends(require_authority),
    db: Session = Depends(get_db),
):
    try:
        result = get_model_service().predict_availability(payload.system_id, payload.horizon_days)
    except NotFoundDomainError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ModelIntegrityError:
        log_audit(db, action="predict.availability", user_id=user.id, target=payload.system_id, result="error", request=request, detail="integrity_failure")
        raise HTTPException(status_code=500, detail="Model integrity verification failed")

    _save_prediction(db, user, payload.model_dump(), result)
    log_audit(db, action="predict.availability", user_id=user.id, target=payload.system_id, result="ok", request=request)
    return PredictionResponse(**result)


@api_router.post("/predict/demand", response_model=PredictionResponse, tags=["predictions"])
@limiter.limit("30/minute")
def predict_demand(
    payload: DemandPredictRequest,
    request: Request,
    user: User = Depends(require_authority),
    db: Session = Depends(get_db),
):
    try:
        result = get_model_service().predict_demand(payload.zone_id, payload.as_of)
    except NotFoundDomainError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ModelIntegrityError:
        log_audit(db, action="predict.demand", user_id=user.id, target=payload.zone_id, result="error", request=request, detail="integrity_failure")
        raise HTTPException(status_code=500, detail="Model integrity verification failed")

    _save_prediction(db, user, payload.model_dump(), result)
    log_audit(db, action="predict.demand", user_id=user.id, target=payload.zone_id, result="ok", request=request)
    return PredictionResponse(**result)


@api_router.get("/recommendations", tags=["recommendations"])
def get_recommendations(
    district_id: str = Query(..., pattern=r"^TN-\d{2}$"),
    target_month: str | None = Query(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$"),
    system_id: str | None = Query(default=None, max_length=50),
    agricultural: bool | None = Query(default=None),
    gw_category: str | None = Query(default=None, max_length=50),
    user: User = Depends(require_general),
    db: Session = Depends(get_db),
):
    if db.get(District, district_id) is None:
        raise HTTPException(status_code=404, detail="District not found")
    return get_model_service().get_recommendations(
        district_id,
        target_month=target_month,
        system_id=system_id,
        agricultural=agricultural,
        gw_category=gw_category,
    )


@api_router.get("/admin/audit", response_model=list[AuditLogOut], tags=["admin"])
def list_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    rows = db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)).all()
    return [AuditLogOut.model_validate(r, from_attributes=True) for r in rows]


@api_router.get("/meta/freshness", tags=["reference"])
def get_freshness(user: User = Depends(require_general)):
    return get_model_service().get_freshness()


@api_router.get("/history/climate", tags=["history"])
def climate_history(
    district_id: str = Query(..., pattern=r"^TN-\d{2}$"),
    start_year: int = Query(default=2015, ge=1981, le=2026),
    end_year: int = Query(default=2026, ge=1981, le=2026),
    user: User = Depends(require_general),
    db: Session = Depends(get_db),
):
    if db.get(District, district_id) is None:
        raise HTTPException(status_code=404, detail="District not found")
    if start_year > end_year:
        raise HTTPException(status_code=422, detail="start_year must be <= end_year")
    try:
        return get_model_service().get_climate_history(
            district_id, start_year=start_year, end_year=end_year
        )
    except NotFoundDomainError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@api_router.get("/history/reservoir", tags=["history"])
def reservoir_history(
    system_id: str = Query(..., min_length=2, max_length=50),
    weeks: int = Query(default=104, ge=4, le=600),
    user: User = Depends(require_authority),
):
    try:
        return get_model_service().get_reservoir_history(system_id, weeks=weeks)
    except NotFoundDomainError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@api_router.get("/history/demand", tags=["history"])
def demand_history(
    days: int = Query(default=90, ge=7, le=1000),
    user: User = Depends(require_authority),
):
    return get_model_service().get_demand_history(days=days)
