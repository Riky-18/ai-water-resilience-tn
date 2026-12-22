"""Train and evaluate Module 3: Weekly reservoir live storage (1 and 4 weeks ahead).

Source: data/raw/reservoir/tn_reservoir_storage_weekly.csv
        (Hugging Face: nameissakthi/tn-water-panels)
Units: converted exactly from BCM to MCM (1 BCM = 1000 MCM).

Strict chronological 70/15/15 split on unique week_ending dates with a gap
equal to the forecast horizon h (1 or 4 weeks) at each boundary:
  - Train: target_date <= D[train_end - 1]
  - Val:   feature_date >= D[train_end] and target_date <= D[val_end - 1]
  - Test:  feature_date >= D[val_end]

Predicts change delta = storage(t+h) - storage(t) and reconstructs
pred = clip(storage(t) + delta_pred, 0, train_max_storage_by_reservoir).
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
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "reservoir" / "tn_reservoir_storage_weekly.csv"
PROCESSED_PARQUET = PROJECT_ROOT / "data" / "processed" / "m3_reservoir_weekly.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"

MIN_WEEKS_REQUIRED = 200  # Exclude sparse/short series (Sathanur=167, Manimuthar=6, Papanasam=6)
HORIZONS = (1, 4)
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray, rmse_persist: float) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    skill = float(1.0 - rmse / rmse_persist) if rmse_persist > 0 else float("nan")
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4), "skill_vs_persist": round(skill, 4)}


def update_registry(entry: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if REGISTRY_PATH.exists():
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    else:
        reg = {"models": {}}
    reg["models"][entry["module"]] = entry
    reg["updated_at"] = datetime.now(timezone.utc).isoformat()
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def build_features(raw: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    df = raw.copy()
    df["week_ending"] = pd.to_datetime(df["week_ending"])
    df["storage_mcm"] = df["live_storage_bcm"] * 1000.0
    df = df.sort_values(["reservoir", "week_ending"]).reset_index(drop=True)

    counts = df.groupby("reservoir")["week_ending"].count()
    included = sorted(counts[counts >= MIN_WEEKS_REQUIRED].index.tolist())
    excluded = sorted(counts[counts < MIN_WEEKS_REQUIRED].index.tolist())
    df = df[df["reservoir"].isin(included)].copy()

    grp = df.groupby("reservoir")
    for lag in (1, 2, 4, 8, 12):
        df[f"lag_{lag}"] = grp["storage_mcm"].shift(lag)

    shifted = grp["storage_mcm"].shift(1)
    df["roll_mean_4"] = (
        shifted.groupby(df["reservoir"])
        .rolling(window=4, min_periods=4)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["roll_mean_12"] = (
        shifted.groupby(df["reservoir"])
        .rolling(window=12, min_periods=12)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["diff_1"] = df["storage_mcm"] - df["lag_1"]

    iso_week = df["week_ending"].dt.isocalendar().week.astype(float)
    df["week_sin"] = np.sin(2.0 * np.pi * iso_week / 52.1775)
    df["week_cos"] = np.cos(2.0 * np.pi * iso_week / 52.1775)
    month = df["week_ending"].dt.month.astype(float)
    df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    # One-hot encode reservoir name (fixed set of included reservoirs)
    res_dummies = pd.get_dummies(df["reservoir"], prefix="res", dtype=float)
    df = pd.concat([df, res_dummies], axis=1)

    df["target_date"] = grp["week_ending"].shift(-horizon)
    df["target_storage_mcm"] = grp["storage_mcm"].shift(-horizon)
    df["target_delta_mcm"] = df["target_storage_mcm"] - df["storage_mcm"]

    feature_cols = [
        "storage_mcm",
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_8",
        "lag_12",
        "roll_mean_4",
        "roll_mean_12",
        "diff_1",
        "week_sin",
        "week_cos",
        "month_sin",
        "month_cos",
        *res_dummies.columns.tolist(),
    ]
    return df, feature_cols, included, excluded


def main() -> int:
    PROCESSED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_CSV)
    # Save processed weekly table (with MCM conversion)
    processed_base = raw.copy()
    processed_base["week_ending"] = pd.to_datetime(processed_base["week_ending"])
    processed_base["storage_mcm"] = processed_base["live_storage_bcm"] * 1000.0
    processed_base.sort_values(["reservoir", "week_ending"]).to_parquet(PROCESSED_PARQUET, index=False)

    all_dates = np.sort(pd.to_datetime(raw["week_ending"]).unique())
    n_dates = len(all_dates)
    train_end_idx = int(0.70 * n_dates)
    val_end_idx = int(0.85 * n_dates)
    train_cutoff = pd.Timestamp(all_dates[train_end_idx - 1])
    val_start = pd.Timestamp(all_dates[train_end_idx])
    val_cutoff = pd.Timestamp(all_dates[val_end_idx - 1])
    test_start = pd.Timestamp(all_dates[val_end_idx])

    horizon_entries = {}
    for h in HORIZONS:
        df, feature_cols, included, excluded = build_features(raw, horizon=h)
        clean = df.dropna(subset=feature_cols + ["target_date", "target_storage_mcm", "target_delta_mcm"]).copy()

        train = clean[clean["target_date"] <= train_cutoff].copy()
        val = clean[(clean["week_ending"] >= val_start) & (clean["target_date"] <= val_cutoff)].copy()
        test = clean[clean["week_ending"] >= test_start].copy()

        # Verify strict gap >= horizon weeks between target windows
        gap_tv = (val["target_date"].min() - train["target_date"].max()).days
        gap_vt = (test["target_date"].min() - val["target_date"].max()).days
        assert gap_tv >= h * 7, f"h={h}: train->val gap too small ({gap_tv} days)"
        assert gap_vt >= h * 7, f"h={h}: val->test gap too small ({gap_vt} days)"

        # Observed max storage in TRAIN ONLY for upper clipping (not an official capacity table)
        train_max_by_res = train.groupby("reservoir")["storage_mcm"].max().to_dict()

        def reconstruct(frame: pd.DataFrame, delta_pred: np.ndarray) -> np.ndarray:
            raw_pred = frame["storage_mcm"].to_numpy() + delta_pred
            upper = frame["reservoir"].map(train_max_by_res).to_numpy(dtype=float)
            return np.clip(raw_pred, 0.0, upper)

        X_train, y_train_delta = train[feature_cols].to_numpy(), train["target_delta_mcm"].to_numpy()
        X_val, y_val = val[feature_cols].to_numpy(), val["target_storage_mcm"].to_numpy()
        X_test, y_test = test[feature_cols].to_numpy(), test["target_storage_mcm"].to_numpy()

        # Reference: persistence
        persist_val = val["storage_mcm"].to_numpy()
        persist_val_rmse = float(root_mean_squared_error(y_val, persist_val))
        persist_val_m = reg_metrics(y_val, persist_val, persist_val_rmse)

        # Light tuning on validation only: Random Forest
        rf_candidates = [
            {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5, "max_features": 0.7},
            {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 8, "max_features": 0.6},
            {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 10, "max_features": 0.8},
        ]
        best_rf = best_rf_m = best_rf_cfg = None
        for cfg in rf_candidates:
            m_rf = RandomForestRegressor(random_state=SEED, n_jobs=-1, **cfg)
            m_rf.fit(X_train, y_train_delta)
            pred_val = reconstruct(val, m_rf.predict(X_val))
            metrics = reg_metrics(y_val, pred_val, persist_val_rmse)
            if best_rf_m is None or metrics["RMSE"] < best_rf_m["RMSE"]:
                best_rf, best_rf_m, best_rf_cfg = m_rf, metrics, cfg

        # Light tuning on validation only: XGBoost
        xgb_candidates = [
            {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0},
            {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 8.0},
            {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 10.0},
        ]
        best_xgb = best_xgb_m = best_xgb_cfg = None
        for cfg in xgb_candidates:
            m_xgb = xgb.XGBRegressor(objective="reg:squarederror", random_state=SEED, n_jobs=-1, **cfg)
            m_xgb.fit(X_train, y_train_delta)
            pred_val = reconstruct(val, m_xgb.predict(X_val))
            metrics = reg_metrics(y_val, pred_val, persist_val_rmse)
            if best_xgb_m is None or metrics["RMSE"] < best_xgb_m["RMSE"]:
                best_xgb, best_xgb_m, best_xgb_cfg = m_xgb, metrics, cfg

        val_dict = {
            "persistence": persist_val_m,
            "random_forest": best_rf_m,
            "xgboost": best_xgb_m,
        }
        best_ml = "random_forest" if best_rf_m["RMSE"] <= best_xgb_m["RMSE"] else "xgboost"
        chosen_overall = min(val_dict, key=lambda k: val_dict[k]["RMSE"])
        beats_ref_val = val_dict[best_ml]["RMSE"] < persist_val_m["RMSE"]

        # Test set evaluated ONCE after selection
        persist_test = test["storage_mcm"].to_numpy()
        persist_test_rmse = float(root_mean_squared_error(y_test, persist_test))
        persist_test_m = reg_metrics(y_test, persist_test, persist_test_rmse)
        rf_test_m = reg_metrics(y_test, reconstruct(test, best_rf.predict(X_test)), persist_test_rmse)
        xgb_test_m = reg_metrics(y_test, reconstruct(test, best_xgb.predict(X_test)), persist_test_rmse)

        rf_path = MODELS_DIR / f"availability_h{h}_rf.joblib"
        xgb_path = MODELS_DIR / f"availability_h{h}_xgb.json"
        joblib.dump(best_rf, rf_path)
        best_xgb.save_model(xgb_path)
        chosen_file = xgb_path if best_ml == "xgboost" else rf_path

        print(f"\n=== AVAILABILITY h={h} WEEK(S) ===")
        print(f"Included reservoirs ({len(included)}): {included}")
        print(f"Excluded short series ({len(excluded)}): {excluded}")
        print(f"Splits: train={len(train):,} (gap_tv={gap_tv}d), val={len(val):,} (gap_vt={gap_vt}d), test={len(test):,}")
        print("Validation (MCM):")
        for k, v in val_dict.items():
            print(f"  {k:15s}: {v}")
        print(f"Best ML on val: {best_ml} | Chosen overall: {chosen_overall} | Beats ref (val): {beats_ref_val}")
        print("Test (MCM, run once):")
        for k, v in (("persistence", persist_test_m), ("random_forest", rf_test_m), ("xgboost", xgb_test_m)):
            print(f"  {k:15s}: {v}")

        horizon_entries[f"h{h}_weeks"] = {
            "horizon_weeks": h,
            "chosen_overall": chosen_overall,
            "best_ml_algorithm": best_ml,
            "beats_reference_val": bool(beats_ref_val),
            "beats_reference_test": bool(
                (xgb_test_m if best_ml == "xgboost" else rf_test_m)["RMSE"] < persist_test_m["RMSE"]
            ),
            "best_ml_file": str(chosen_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": sha256_file(chosen_file),
            "artifacts": {
                "random_forest": {"file": f"models/availability_h{h}_rf.joblib", "sha256": sha256_file(rf_path), "params": best_rf_cfg},
                "xgboost": {"file": f"models/availability_h{h}_xgb.json", "sha256": sha256_file(xgb_path), "params": best_xgb_cfg},
            },
            "features": feature_cols,
            "included_reservoirs": included,
            "excluded_short_reservoirs": excluded,
            "splits": {
                "train": {"rows": int(len(train)), "target_range": f"{train['target_date'].min():%Y-%m-%d}..{train['target_date'].max():%Y-%m-%d}"},
                "val": {"rows": int(len(val)), "target_range": f"{val['target_date'].min():%Y-%m-%d}..{val['target_date'].max():%Y-%m-%d}", "gap_days_after_train": int(gap_tv)},
                "test": {"rows": int(len(test)), "target_range": f"{test['target_date'].min():%Y-%m-%d}..{test['target_date'].max():%Y-%m-%d}", "gap_days_after_val": int(gap_vt)},
            },
            "val_metrics": val_dict,
            "test_metrics": {
                "persistence": persist_test_m,
                "random_forest": rf_test_m,
                "xgboost": xgb_test_m,
            },
            "train_max_storage_mcm": {k: round(float(v), 4) for k, v in train_max_by_res.items()},
        }

    entry = {
        "module": "m3_availability",
        "version": "v1.0-mvp",
        "units": "MCM (converted from live_storage_bcm * 1000)",
        "data_file": "data/raw/reservoir/tn_reservoir_storage_weekly.csv",
        "data_hash": sha256_file(RAW_CSV),
        "horizons": horizon_entries,
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
        },
        "status": "approved_ml" if all(h["beats_reference_val"] for h in horizon_entries.values()) else "mixed_or_experimental",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    update_registry(entry)
    print(f"\nUpdated {REGISTRY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
