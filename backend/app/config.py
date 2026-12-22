"""Application settings loaded from environment / .env (no hardcoded secrets)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ENV: str = "development"
    DATABASE_URL: str = "sqlite:///./water_resilience.db"
    JWT_SECRET: str = "DEV_ONLY_UNSAFE_DEFAULT_OVERRIDE_IN_ENV_32BYTES_MIN"
    JWT_ISSUER: str = "water-resilience-api"
    JWT_AUDIENCE: str = "water-resilience-client"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    MODEL_DIR: str = "models"
    DATA_PROCESSED_DIR: str = "data/processed"
    DISTRICTS_CSV: str = "data/external/districts.csv"
    ALLOWED_ORIGINS: str = "http://localhost:8501,http://127.0.0.1:8501"
    API_BASE_URL: str = "http://127.0.0.1:8000"

    @property
    def model_dir_path(self) -> Path:
        p = Path(self.MODEL_DIR)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def processed_dir_path(self) -> Path:
        p = Path(self.DATA_PROCESSED_DIR)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def districts_csv_path(self) -> Path:
        p = Path(self.DISTRICTS_CSV)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
