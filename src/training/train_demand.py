"""Train and evaluate Module 4: Daily water demand forecasting (t+1 to t+7).

LABEL: "Istanbul proxy"
WARNING: Built from Istanbul municipal open data (IBB / Kaggle mirror) purely to
validate the pipeline. MUST NOT be presented as a Tamil Nadu forecast.

Strategy (Section 3.4):
  - Direct multi-horizon: one model per horizon h in 1..7 days ahead.
  - Predicts difference vs seasonal naive: delta = y(t+h) - y(t+h-7)
    (handles long-term demand growth trend without tree extrapolation bias).
  - Features at time t: demand_t, lags 1, 2, 7, 14, 28, shifted rolling means
    (7d and 30d with shift(1)), calendar features for target date t+h.
  - Chronological 70/15/15 split with gap >= h days at each boundary.
  - Reference: seasonal naive y_hat(t+h) = y(t+h-7).
  - Models: Random Forest Regressor vs XGBoost Regressor.
  - Metrics: MAE, RMSE, MAPE (%), WAPE (%), skill vs seasonal naive.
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
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "demand" / "Istanbul_BarrageIntakeandConsumption.csv"
MANIFEST_JSON = PROJECT_ROOT / "data" / "raw" / "demand" / "manifest.json"
PROCESSED_PARQUET = PROJECT_ROOT / "data" / "processed" / "m4_demand_daily_istanbul_proxy.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"

PROXY_LABEL = "Istanbul proxy"
HORIZONS = (1, 2, 3, 4, 5, 6, 7)
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def demand_metrics(y_true: np.ndarray, y_pred: np.ndarray, rmse_ref: float) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    nonzero = y_true != 0
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0)
    wape = float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100.0)
    skill = float(1.0 - rmse / rmse_ref) if rmse_ref > 0 else float("nan")
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE_pct": round(mape, 4),
        "WAPE_pct": round(wape, 4),
        "skill_vs_snaive": round(skill, 4),
    }


def update_registry(entry: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if REGISTRY_PATH.exists():
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    else:
        reg = {"models": {}}
    reg["models"][entry["module"]] = entry
    reg["updated_at"] = datetime.now(timezone.utc).isoformat()
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def build_base_frame(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["demand_m3"] = pd.to_numeric(df["Total_Consumption"], errors="coerce")
    df["label"] = PROXY_LABEL

    # Lags known at day t
    for lag in (1, 2, 7, 14, 28):
        df[f"lag_{lag}"] = df["demand_m3"].shift(lag)

    # Section 3.4 & 7.3: shifted rolling means (shift(1) before rolling)
    shifted = df["demand_m3"].shift(1)
    df["roll_mean_7"] = shifted.rolling(window=7, min_periods=7).mean()
    df["roll_mean_30"] = shifted.rolling(window=30, min_periods=30).mean()
    return df


def build_horizon_frame(base: pd.DataFrame, h: int) -> tuple[pd.DataFrame, list[str]]:
    df = base.copy()
    df["target_date"] = df["date"].shift(-h)
    df["target_demand_m3"] = df["demand_m3"].shift(-h)
    # Seasonal naive: y(t+h-7); always <= t for h in 1..7
    df["snaive_pred"] = df["demand_m3"].shift(-(h - 7))
    df["target_delta_vs_snaive"] = df["target_demand_m3"] - df["snaive_pred"]

    # Calendar features for target date t+h (always known in advance)
    df["target_weekday"] = df["target_date"].dt.dayofweek.astype(float)
    df["target_is_weekend"] = (df["target_weekday"] >= 5).astype(float)
    month = df["target_date"].dt.month.astype(float)
    df["target_month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["target_month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    doy = df["target_date"].dt.dayofyear.astype(float)
    df["target_doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["target_doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    feature_cols = [
        "demand_m3",
        "lag_1",
        "lag_2",
        "lag_7",
        "lag_14",
        "lag_28",
        "roll_mean_7",
        "roll_mean_30",
        "target_weekday",
        "target_is_weekend",
        "target_month_sin",
        "target_month_cos",
        "target_doy_sin",
        "target_doy_cos",
    ]
    return df, feature_cols


def main() -> int:
    PROCESSED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_CSV)
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    base = build_base_frame(raw)

    zero_count = int((base["demand_m3"] == 0).sum())
    dup_dates = int(base["date"].duplicated().sum())
    base[["date", "demand_m3", "lag_1", "lag_2", "lag_7", "lag_14", "lag_28", "roll_mean_7", "roll_mean_30", "label"]].to_parquet(
        PROCESSED_PARQUET, index=False
    )

    all_dates = base["date"].to_numpy()
    n_dates = len(all_dates)
    train_end_idx = int(0.70 * n_dates)
    val_end_idx = int(0.85 * n_dates)
    train_cutoff = pd.Timestamp(all_dates[train_end_idx - 1])
    val_start = pd.Timestamp(all_dates[train_end_idx])
    val_cutoff = pd.Timestamp(all_dates[val_end_idx - 1])
    test_start = pd.Timestamp(all_dates[val_end_idx])

    print(f"=== MODULE 4: WATER DEMAND ({PROXY_LABEL}) ===")
    print(f"Rows: {len(base):,} | Range: {base['date'].min():%Y-%m-%d}..{base['date'].max():%Y-%m-%d}")
    print(f"Zeros in target: {zero_count} | Duplicate dates: {dup_dates}")
    print(f"Date cutoffs: train<={train_cutoff:%Y-%m-%d} | val={val_start:%Y-%m-%d}..{val_cutoff:%Y-%m-%d} | test>={test_start:%Y-%m-%d}\n")

    rf_params = {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 10, "max_features": 0.7}
    xgb_params = {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0}

    horizon_entries = {}
    for h in HORIZONS:
        df, feature_cols = build_horizon_frame(base, h)
        clean = df.dropna(subset=feature_cols + ["target_date", "target_demand_m3", "snaive_pred", "target_delta_vs_snaive"]).copy()

        train = clean[clean["target_date"] <= train_cutoff].copy()
        val = clean[(clean["date"] >= val_start) & (clean["target_date"] <= val_cutoff)].copy()
        test = clean[clean["date"] >= test_start].copy()

        gap_tv = (val["target_date"].min() - train["target_date"].max()).days
        gap_vt = (test["target_date"].min() - val["target_date"].max()).days
        assert gap_tv >= h, f"h={h}: train->val gap {gap_tv} < {h}"
        assert gap_vt >= h, f"h={h}: val->test gap {gap_vt} < {h}"

        X_train, y_train_delta = train[feature_cols].to_numpy(), train["target_delta_vs_snaive"].to_numpy()
        X_val, y_val = val[feature_cols].to_numpy(), val["target_demand_m3"].to_numpy()
        X_test, y_test = test[feature_cols].to_numpy(), test["target_demand_m3"].to_numpy()
        snaive_val = val["snaive_pred"].to_numpy()
        snaive_test = test["snaive_pred"].to_numpy()

        # Fit RF & XGBoost on delta vs seasonal naive
        m_rf = RandomForestRegressor(random_state=SEED, n_jobs=-1, **rf_params)
        m_rf.fit(X_train, y_train_delta)
        rf_val_pred = np.clip(snaive_val + m_rf.predict(X_val), 0.0, None)

        m_xgb = xgb.XGBRegressor(objective="reg:squarederror", random_state=SEED, n_jobs=-1, **xgb_params)
        m_xgb.fit(X_train, y_train_delta)
        xgb_val_pred = np.clip(snaive_val + m_xgb.predict(X_val), 0.0, None)

        snaive_val_rmse = float(root_mean_squared_error(y_val, snaive_val))
        val_dict = {
            "seasonal_naive": demand_metrics(y_val, snaive_val, snaive_val_rmse),
            "random_forest": demand_metrics(y_val, rf_val_pred, snaive_val_rmse),
            "xgboost": demand_metrics(y_val, xgb_val_pred, snaive_val_rmse),
        }

        best_ml = "random_forest" if val_dict["random_forest"]["RMSE"] <= val_dict["xgboost"]["RMSE"] else "xgboost"
        chosen_overall = min(val_dict, key=lambda k: val_dict[k]["RMSE"])
        beats_ref_val = val_dict[best_ml]["RMSE"] < val_dict["seasonal_naive"]["RMSE"]

        # Test set evaluated ONCE after selection
        rf_test_pred = np.clip(snaive_test + m_rf.predict(X_test), 0.0, None)
        xgb_test_pred = np.clip(snaive_test + m_xgb.predict(X_test), 0.0, None)
        snaive_test_rmse = float(root_mean_squared_error(y_test, snaive_test))
        test_dict = {
            "seasonal_naive": demand_metrics(y_test, snaive_test, snaive_test_rmse),
            "random_forest": demand_metrics(y_test, rf_test_pred, snaive_test_rmse),
            "xgboost": demand_metrics(y_test, xgb_test_pred, snaive_test_rmse),
        }

        rf_path = MODELS_DIR / f"demand_h{h}_rf.joblib"
        xgb_path = MODELS_DIR / f"demand_h{h}_xgb.json"
        joblib.dump(m_rf, rf_path)
        m_xgb.save_model(xgb_path)
        chosen_file = xgb_path if best_ml == "xgboost" else rf_path

        print(
            f"h={h} | rows tr={len(train)}/va={len(val)}/te={len(test)} | "
            f"VAL WAPE: sn={val_dict['seasonal_naive']['WAPE_pct']:.2f}% rf={val_dict['random_forest']['WAPE_pct']:.2f}% xgb={val_dict['xgboost']['WAPE_pct']:.2f}% | "
            f"TEST WAPE: sn={test_dict['seasonal_naive']['WAPE_pct']:.2f}% rf={test_dict['random_forest']['WAPE_pct']:.2f}% xgb={test_dict['xgboost']['WAPE_pct']:.2f}% | "
            f"chosen={chosen_overall}"
        )

        horizon_entries[f"h{h}_days"] = {
            "horizon_days": h,
            "chosen_overall": chosen_overall,
            "best_ml_algorithm": best_ml,
            "beats_reference_val": bool(beats_ref_val),
            "beats_reference_test": bool(test_dict[best_ml]["RMSE"] < test_dict["seasonal_naive"]["RMSE"]),
            "best_ml_file": str(chosen_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": sha256_file(chosen_file),
            "artifacts": {
                "random_forest": {"file": f"models/demand_h{h}_rf.joblib", "sha256": sha256_file(rf_path), "params": rf_params},
                "xgboost": {"file": f"models/demand_h{h}_xgb.json", "sha256": sha256_file(xgb_path), "params": xgb_params},
            },
            "splits": {
                "train_rows": int(len(train)),
                "val_rows": int(len(val)),
                "test_rows": int(len(test)),
                "gap_tv_days": int(gap_tv),
                "gap_vt_days": int(gap_vt),
            },
            "val_metrics": val_dict,
            "test_metrics": test_dict,
        }

    # Aggregate mean metrics across h=1..7 for summary
    avg_val = {
        m: {
            k: round(float(np.mean([h["val_metrics"][m][k] for h in horizon_entries.values()])), 4)
            for k in ("MAE", "RMSE", "MAPE_pct", "WAPE_pct", "skill_vs_snaive")
        }
        for m in ("seasonal_naive", "random_forest", "xgboost")
    }
    avg_test = {
        m: {
            k: round(float(np.mean([h["test_metrics"][m][k] for h in horizon_entries.values()])), 4)
            for k in ("MAE", "RMSE", "MAPE_pct", "WAPE_pct", "skill_vs_snaive")
        }
        for m in ("seasonal_naive", "random_forest", "xgboost")
    }

    print("\n=== MEAN ACROSS h=1..7 DAYS (m3/day) ===")
    print("Validation:")
    for m, d in avg_val.items():
        print(f"  {m:15s}: {d}")
    print("Test (run once):")
    for m, d in avg_test.items():
        print(f"  {m:15s}: {d}")

    entry = {
        "module": "m4_demand",
        "label": PROXY_LABEL,
        "proxy_warning": "Istanbul municipal proxy only. MUST NOT be presented as a Tamil Nadu forecast.",
        "version": "v1.0-mvp",
        "units": "m3/day (1,000 m3/day = 1 MLD)",
        "source": manifest,
        "data_file": "data/raw/demand/Istanbul_BarrageIntakeandConsumption.csv",
        "data_hash": sha256_file(RAW_CSV),
        "processed_file": "data/processed/m4_demand_daily_istanbul_proxy.parquet",
        "rows": int(len(base)),
        "date_range": f"{base['date'].min():%Y-%m-%d}..{base['date'].max():%Y-%m-%d}",
        "zero_targets": zero_count,
        "duplicate_dates": dup_dates,
        "mean_val_metrics": avg_val,
        "mean_test_metrics": avg_test,
        "horizons": horizon_entries,
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
        },
        "status": "proxy_approved_ml" if all(h["beats_reference_val"] for h in horizon_entries.values()) else "proxy_mixed_or_experimental",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    update_registry(entry)
    print(f"\nUpdated {REGISTRY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
