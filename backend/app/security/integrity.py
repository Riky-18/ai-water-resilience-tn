"""Model integrity verification via SHA-256 against models/registry.json (Section 8.4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import xgboost as xgb

from backend.app.config import PROJECT_ROOT, get_settings


class ModelIntegrityError(RuntimeError):
    """Raised when a model file is missing or its SHA-256 does not match registry.json."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_registry(registry_path: Path | None = None) -> dict[str, Any]:
    path = registry_path or (get_settings().model_dir_path / "registry.json")
    if not path.exists():
        raise ModelIntegrityError(f"Model registry not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_sha256(file_path: Path, expected_sha256: str) -> None:
    if not file_path.exists():
        raise ModelIntegrityError(f"Model artifact missing: {file_path}")
    actual = sha256_file(file_path)
    if actual.lower() != expected_sha256.lower():
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected_sha256}, got {actual}"
        )


def load_verified_model(
    rel_file: str,
    expected_sha256: str,
    algorithm: str,
    *,
    is_classifier: bool = False,
) -> Any:
    """Verify SHA-256 first, then load XGBoost JSON or scikit-learn joblib model."""
    full_path = Path(rel_file)
    if not full_path.is_absolute():
        full_path = PROJECT_ROOT / rel_file

    verify_sha256(full_path, expected_sha256)

    if full_path.suffix == ".json" or algorithm == "xgboost":
        model = xgb.XGBClassifier() if is_classifier else xgb.XGBRegressor()
        model.load_model(full_path)
        return model
    return joblib.load(full_path)
