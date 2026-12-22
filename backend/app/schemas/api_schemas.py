"""Strict Pydantic v2 request/response schemas (extra='forbid' per Section 8.3)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RegisterRequest(StrictModel):
    email: EmailStr
    password: str = Field(..., min_length=12, max_length=128)


class LoginRequest(StrictModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(StrictModel):
    refresh_token: str = Field(..., min_length=16, max_length=512)


class LogoutRequest(StrictModel):
    refresh_token: str | None = Field(default=None, max_length=512)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    role: str


class UserSummary(BaseModel):
    id: int
    email: str
    role: str
    active: bool


class DistrictOut(BaseModel):
    id: str
    name: str
    headquarters: str
    latitude: float
    longitude: float


class RainfallPredictRequest(StrictModel):
    district_id: str = Field(..., pattern=r"^TN-\d{2}$")
    target_month: str = Field(..., pattern=r"^\d{4}-(0[1-9]|1[0-2])$")


class DroughtPredictRequest(StrictModel):
    district_id: str = Field(..., pattern=r"^TN-\d{2}$")
    as_of: str = Field(..., pattern=r"^\d{4}-(0[1-9]|1[0-2])$")


class AvailabilityPredictRequest(StrictModel):
    system_id: str = Field(..., min_length=2, max_length=50)
    horizon_days: Literal[7, 28] = 7


class DemandPredictRequest(StrictModel):
    zone_id: str = Field(default="istanbul_proxy", min_length=2, max_length=50)
    as_of: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class AuditLogOut(BaseModel):
    id: int
    user_id: int | None
    action: str
    target: str | None
    result: str
    ip: str | None
    request_id: str | None
    detail: str | None
    created_at: datetime


class PredictionResponse(BaseModel):
    module: str
    label: str
    model_version: str
    algorithm: str
    status: str
    location_id: str
    data_date: str
    target_date: str
    unit: str
    value: Any
    is_stale: bool = False
    limitation_note: str
    details: dict[str, Any] = Field(default_factory=dict)
