"""Train and evaluate Module 1: Monthly district rainfall prediction (t+1).

Models compared:
  - Climatology (reference; district x calendar-month mean fit on 1981-2014 only)
  - Random Forest Regressor (light tuning on validation 2015-2019)
  - XGBoost Regressor (light tuning on validation 2015-2019)

Strict chronological split (no random split):
  - Train: target_month <= 2014-12
  - Val:   2015-01 <= target_month <= 2019-12
  - Test:  2020-01 <= target_month <= 2025-12  (evaluated ONCE after selection)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[2]
M1_PARQUET = PROJECT_ROOT / "data" / "processed" / "m1_rainfall.parquet"
CLIM_JSON = PROJECT_ROOT / "models" / "rainfall_climatology.json"
MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"

FEATURE_COLS = [
    "rain_mm",
    "rain_lag_1",
    "rain_lag_2",
    "rain_lag_3",
    "rain_lag_12",
    "rain_roll_3",
    "rain_roll_6",
    "T2M_mean",
    "RH2M_mean",
    "PS_mean",
    "WS10M_mean",
    "month_sin",
    "month_cos",
    "latitude",
    "longitude",
]
TARGET_COL = "target_rain_mm"
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, rmse_clim: float) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    skill = float(1.0 - (rmse / rmse_clim)) if rmse_clim > 0 else float("nan")
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4), "skill_vs_clim": round(skill, 4)}


def predict_climatology(df: pd.DataFrame, clim_values: dict) -> np.ndarray:
    preds = [
        clim_values[str(d)][str(int(m))]
        for d, m in zip(df["district_id"], df["target_month_num"])
    ]
    return np.asarray(preds, dtype=float)


def update_registry(entry: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if REGISTRY_PATH.exists():
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    else:
        reg = {"models": {}}
    reg["models"][entry["module"]] = entry
    reg["updated_at"] = datetime.now(timezone.utc).isoformat()
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(M1_PARQUET)
    clim_meta = json.loads(CLIM_JSON.read_text(encoding="utf-8"))
    clim_values = clim_meta["values"]

    clean = df.dropna(subset=FEATURE_COLS + [TARGET_COL, "target_month"]).copy()
    clean["target_month"] = pd.to_datetime(clean["target_month"])

    train = clean[clean["target_month"] <= "2014-12-01"].copy()
    val = clean[(clean["target_month"] >= "2015-01-01") & (clean["target_month"] <= "2019-12-01")].copy()
    test = clean[(clean["target_month"] >= "2020-01-01") & (clean["target_month"] <= "2025-12-01")].copy()

    print(f"Rainfall split sizes: train={len(train):,}, val={len(val):,}, test={len(test):,}")
    print(f"  train target_month: {train['target_month'].min():%Y-%m}..{train['target_month'].max():%Y-%m}")
    print(f"  val   target_month: {val['target_month'].min():%Y-%m}..{val['target_month'].max():%Y-%m}")
    print(f"  test  target_month: {test['target_month'].min():%Y-%m}..{test['target_month'].max():%Y-%m}")

    X_train, y_train = train[FEATURE_COLS].to_numpy(), train[TARGET_COL].to_numpy()
    X_val, y_val = val[FEATURE_COLS].to_numpy(), val[TARGET_COL].to_numpy()
    X_test, y_test = test[FEATURE_COLS].to_numpy(), test[TARGET_COL].to_numpy()

    # Reference baseline: climatology (fit on 1981-2014 only)
    clim_val_pred = predict_climatology(val, clim_values)
    clim_val_rmse = float(root_mean_squared_error(y_val, clim_val_pred))
    clim_val_metrics = regression_metrics(y_val, clim_val_pred, clim_val_rmse)

    # Light tuning on validation only: Random Forest
    rf_candidates = [
        {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 5, "max_features": 0.7},
        {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 10, "max_features": 0.5},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 8, "max_features": 0.6},
    ]
    best_rf = None
    best_rf_metrics = None
    best_rf_cfg = None
    for cfg in rf_candidates:
        model = RandomForestRegressor(random_state=SEED, n_jobs=-1, **cfg)
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_val), 0.0, None)
        m = regression_metrics(y_val, pred, clim_val_rmse)
        if best_rf_metrics is None or m["RMSE"] < best_rf_metrics["RMSE"]:
            best_rf, best_rf_metrics, best_rf_cfg = model, m, cfg

    # Light tuning on validation only: XGBoost
    xgb_candidates = [
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0},
        {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0},
        {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 5.0},
    ]
    best_xgb = None
    best_xgb_metrics = None
    best_xgb_cfg = None
    for cfg in xgb_candidates:
        model = xgb.XGBRegressor(
            random_state=SEED,
            n_jobs=-1,
            objective="reg:squarederror",
            **cfg,
        )
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_val), 0.0, None)
        m = regression_metrics(y_val, pred, clim_val_rmse)
        if best_xgb_metrics is None or m["RMSE"] < best_xgb_metrics["RMSE"]:
            best_xgb, best_xgb_metrics, best_xgb_cfg = model, m, cfg

    # Choose best model on validation RMSE
    candidates_val = {
        "climatology": clim_val_metrics,
        "random_forest": best_rf_metrics,
        "xgboost": best_xgb_metrics,
    }
    best_ml_name = "random_forest" if best_rf_metrics["RMSE"] <= best_xgb_metrics["RMSE"] else "xgboost"
    chosen_name = min(candidates_val, key=lambda k: candidates_val[k]["RMSE"])
    beats_ref = candidates_val[best_ml_name]["RMSE"] < clim_val_metrics["RMSE"]

    print("\n=== RAINFALL VALIDATION (2015-2019) ===")
    for name, m in candidates_val.items():
        print(f"  {name:15s}: {m}")
    print(f"  Best ML on val: {best_ml_name} | Best overall (incl. reference): {chosen_name} | Beats ref: {beats_ref}")

    # Evaluate test ONCE after selection
    clim_test_pred = predict_climatology(test, clim_values)
    clim_test_rmse = float(root_mean_squared_error(y_test, clim_test_pred))
    clim_test_metrics = regression_metrics(y_test, clim_test_pred, clim_test_rmse)
    rf_test_metrics = regression_metrics(y_test, np.clip(best_rf.predict(X_test), 0.0, None), clim_test_rmse)
    xgb_test_metrics = regression_metrics(y_test, np.clip(best_xgb.predict(X_test), 0.0, None), clim_test_rmse)

    print("\n=== RAINFALL TEST (2020-2025, run once) ===")
    print(f"  {'climatology':15s}: {clim_test_metrics}")
    print(f"  {'random_forest':15s}: {rf_test_metrics}")
    print(f"  {'xgboost':15s}: {xgb_test_metrics}")

    # Save artifacts (XGBoost as native JSON, RF as joblib)
    rf_path = MODELS_DIR / "rainfall_rf.joblib"
    xgb_path = MODELS_DIR / "rainfall_xgb.json"
    joblib.dump(best_rf, rf_path)
    best_xgb.save_model(xgb_path)

    chosen_file = xgb_path if best_ml_name == "xgboost" else rf_path
    chosen_cfg = best_xgb_cfg if best_ml_name == "xgboost" else best_rf_cfg

    entry = {
        "module": "m1_rainfall",
        "version": "v1.0-mvp",
        "chosen_overall": chosen_name,
        "best_ml_algorithm": best_ml_name,
        "beats_reference_val": bool(beats_ref),
        "beats_reference_test": bool(
            (xgb_test_metrics if best_ml_name == "xgboost" else rf_test_metrics)["RMSE"] < clim_test_metrics["RMSE"]
        ),
        "best_ml_file": str(chosen_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(chosen_file),
        "artifacts": {
            "climatology": {"file": "models/rainfall_climatology.json", "sha256": sha256_file(CLIM_JSON)},
            "random_forest": {"file": "models/rainfall_rf.joblib", "sha256": sha256_file(rf_path), "params": best_rf_cfg},
            "xgboost": {"file": "models/rainfall_xgb.json", "sha256": sha256_file(xgb_path), "params": best_xgb_cfg},
        },
        "data_file": "data/processed/m1_rainfall.parquet",
        "data_hash": sha256_file(M1_PARQUET),
        "features": FEATURE_COLS,
        "target": TARGET_COL,
        "splits": {
            "train": {"target_range": "1982-01..2014-12", "rows": int(len(train))},
            "val": {"target_range": "2015-01..2019-12", "rows": int(len(val))},
            "test": {"target_range": "2020-01..2025-12", "rows": int(len(test))},
        },
        "val_metrics": candidates_val,
        "test_metrics": {
            "climatology": clim_test_metrics,
            "random_forest": rf_test_metrics,
            "xgboost": xgb_test_metrics,
        },
        "best_ml_params": chosen_cfg,
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
        },
        "status": "approved_ml" if beats_ref else "experimental_reference_preferred",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    update_registry(entry)

    summary_out = MODELS_DIR / "m1_rainfall_eval.json"
    summary_out.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    print(f"\nSaved models and updated {REGISTRY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
