"""Train and evaluate Module 2: Drought risk classification (SPI-3 class at t+3).

Classes (Section 3.2):
  0 = Low    (SPI-3 > -1.0)
  1 = Medium (-1.5 < SPI-3 <= -1.0)
  2 = High   (SPI-3 <= -1.5)

Models compared:
  - Persistence classifier (reference: predict class(t+3) = class(t))
  - Random Forest Classifier (class_weight='balanced', light tuning on val)
  - XGBoost Classifier (balanced sample weights, light tuning on val)

Strict chronological split with 3-month gap at each boundary (Section 7.2):
  - Train: target_month <= 2014-12  (feature_month <= 2014-09)
  - Val:   feature_month >= 2015-01 and target_month <= 2019-12
           (target_month 2015-04..2019-12 -> 3-month gap after train)
  - Test:  feature_month >= 2020-01 and target_month <= 2025-12
           (target_month 2020-04..2025-12 -> 3-month gap after val)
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
M2_PARQUET = PROJECT_ROOT / "data" / "processed" / "m2_drought.parquet"
SPI_PARAMS_JSON = PROJECT_ROOT / "models" / "spi_params.json"
MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"

CLASS_NAMES = ["Low", "Medium", "High"]
CLASS_TO_INT = {name: i for i, name in enumerate(CLASS_NAMES)}

FEATURE_COLS = [
    "spi_1",
    "spi_3",
    "spi_6",
    "spi_12",
    "rain_mm",
    "rain_anom_mm",
    "T2M_mean",
    "RH2M_mean",
    "PS_mean",
    "WS10M_mean",
    "month_sin",
    "month_cos",
    "latitude",
    "longitude",
]
TARGET_COL = "target_spi3_class"
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_classifier(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None = None) -> dict:
    report = classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    roc_auc_ovr = None
    if y_proba is not None and len(np.unique(y_true)) == 3:
        try:
            roc_auc_ovr = round(float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")), 4)
        except ValueError:
            roc_auc_ovr = None

    return {
        "macro_F1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "high_recall": round(float(report["High"]["recall"]), 4),
        "high_precision": round(float(report["High"]["precision"]), 4),
        "high_F1": round(float(report["High"]["f1-score"]), 4),
        "medium_F1": round(float(report["Medium"]["f1-score"]), 4),
        "low_F1": round(float(report["Low"]["f1-score"]), 4),
        "roc_auc_ovr": roc_auc_ovr,
        "confusion_matrix": cm,
        "per_class": {
            c: {k: round(float(report[c][k]), 4) for k in ("precision", "recall", "f1-score", "support")}
            for c in CLASS_NAMES
        },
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


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(M2_PARQUET)
    clean = df.dropna(subset=FEATURE_COLS + ["spi3_class", TARGET_COL, "target_month"]).copy()
    clean["month"] = pd.to_datetime(clean["month"])
    clean["target_month"] = pd.to_datetime(clean["target_month"])
    clean["y"] = clean[TARGET_COL].map(CLASS_TO_INT).astype(int)
    clean["persist_pred"] = clean["spi3_class"].map(CLASS_TO_INT).astype(int)

    # 3-month gap at each boundary (Section 7.2)
    train = clean[clean["target_month"] <= "2014-12-01"].copy()
    val = clean[(clean["month"] >= "2015-01-01") & (clean["target_month"] <= "2019-12-01")].copy()
    test = clean[(clean["month"] >= "2020-01-01") & (clean["target_month"] <= "2025-12-01")].copy()

    # Verify strict 3-month gap between target periods
    assert (val["target_month"].min() - train["target_month"].max()).days >= 90
    assert (test["target_month"].min() - val["target_month"].max()).days >= 90

    print(f"Drought split sizes: train={len(train):,}, val={len(val):,}, test={len(test):,}")
    print(f"  train feature: {train['month'].min():%Y-%m}..{train['month'].max():%Y-%m} | target: {train['target_month'].min():%Y-%m}..{train['target_month'].max():%Y-%m}")
    print(f"  val   feature: {val['month'].min():%Y-%m}..{val['month'].max():%Y-%m} | target: {val['target_month'].min():%Y-%m}..{val['target_month'].max():%Y-%m}")
    print(f"  test  feature: {test['month'].min():%Y-%m}..{test['month'].max():%Y-%m} | target: {test['target_month'].min():%Y-%m}..{test['target_month'].max():%Y-%m}")
    print("  Class counts (train/val/test):")
    for split_name, split_df in (("train", train), ("val", val), ("test", test)):
        counts = split_df[TARGET_COL].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
        print(f"    {split_name:5s}: {counts}")

    X_train, y_train = train[FEATURE_COLS].to_numpy(), train["y"].to_numpy()
    X_val, y_val = val[FEATURE_COLS].to_numpy(), val["y"].to_numpy()
    X_test, y_test = test[FEATURE_COLS].to_numpy(), test["y"].to_numpy()

    # Reference baseline: persistence
    persist_val_metrics = eval_classifier(y_val, val["persist_pred"].to_numpy())

    # Balanced sample weights for XGBoost
    sample_weight_train = compute_sample_weight(class_weight="balanced", y=y_train)

    # Light tuning on validation only: Random Forest (class_weight='balanced')
    rf_candidates = [
        {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 10, "max_features": 0.6},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 15, "max_features": 0.5},
        {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 20, "max_features": 0.7},
    ]
    best_rf = None
    best_rf_metrics = None
    best_rf_cfg = None
    for cfg in rf_candidates:
        model = RandomForestClassifier(
            class_weight="balanced", random_state=SEED, n_jobs=-1, **cfg
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        proba = model.predict_proba(X_val)
        m = eval_classifier(y_val, pred, proba)
        if best_rf_metrics is None or (m["macro_F1"], m["high_recall"]) > (
            best_rf_metrics["macro_F1"],
            best_rf_metrics["high_recall"],
        ):
            best_rf, best_rf_metrics, best_rf_cfg = model, m, cfg

    # Light tuning on validation only: XGBoost (balanced sample weights)
    xgb_candidates = [
        {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0},
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 8.0},
    ]
    best_xgb = None
    best_xgb_metrics = None
    best_xgb_cfg = None
    for cfg in xgb_candidates:
        model = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=SEED,
            n_jobs=-1,
            **cfg,
        )
        model.fit(X_train, y_train, sample_weight=sample_weight_train)
        pred = model.predict(X_val)
        proba = model.predict_proba(X_val)
        m = eval_classifier(y_val, pred, proba)
        if best_xgb_metrics is None or (m["macro_F1"], m["high_recall"]) > (
            best_xgb_metrics["macro_F1"],
            best_xgb_metrics["high_recall"],
        ):
            best_xgb, best_xgb_metrics, best_xgb_cfg = model, m, cfg

    candidates_val = {
        "persistence": persist_val_metrics,
        "random_forest": best_rf_metrics,
        "xgboost": best_xgb_metrics,
    }
    best_ml_name = (
        "random_forest"
        if (best_rf_metrics["macro_F1"], best_rf_metrics["high_recall"])
        >= (best_xgb_metrics["macro_F1"], best_xgb_metrics["high_recall"])
        else "xgboost"
    )
    chosen_name = max(
        candidates_val, key=lambda k: (candidates_val[k]["macro_F1"], candidates_val[k]["high_recall"])
    )
    beats_ref = candidates_val[best_ml_name]["macro_F1"] > persist_val_metrics["macro_F1"]

    print("\n=== DROUGHT VALIDATION (2015-2019, 3-mo gap) ===")
    for name, m in candidates_val.items():
        print(
            f"  {name:15s}: macro_F1={m['macro_F1']:.4f} high_recall={m['high_recall']:.4f} "
            f"roc_auc={m['roc_auc_ovr']} cm={m['confusion_matrix']}"
        )
    print(f"  Best ML on val: {best_ml_name} | Best overall (incl. reference): {chosen_name} | Beats ref: {beats_ref}")

    # Evaluate test ONCE after selection
    persist_test_metrics = eval_classifier(y_test, test["persist_pred"].to_numpy())
    rf_test_metrics = eval_classifier(y_test, best_rf.predict(X_test), best_rf.predict_proba(X_test))
    xgb_test_metrics = eval_classifier(y_test, best_xgb.predict(X_test), best_xgb.predict_proba(X_test))

    print("\n=== DROUGHT TEST (2020-2025, 3-mo gap, run once) ===")
    for name, m in (
        ("persistence", persist_test_metrics),
        ("random_forest", rf_test_metrics),
        ("xgboost", xgb_test_metrics),
    ):
        print(
            f"  {name:15s}: macro_F1={m['macro_F1']:.4f} high_recall={m['high_recall']:.4f} "
            f"roc_auc={m['roc_auc_ovr']} cm={m['confusion_matrix']}"
        )

    # Save artifacts (XGBoost as native JSON, RF as joblib)
    rf_path = MODELS_DIR / "drought_rf.joblib"
    xgb_path = MODELS_DIR / "drought_xgb.json"
    joblib.dump(best_rf, rf_path)
    best_xgb.save_model(xgb_path)

    chosen_file = xgb_path if best_ml_name == "xgboost" else rf_path
    chosen_cfg = best_xgb_cfg if best_ml_name == "xgboost" else best_rf_cfg

    entry = {
        "module": "m2_drought",
        "version": "v1.0-mvp",
        "chosen_overall": chosen_name,
        "best_ml_algorithm": best_ml_name,
        "beats_reference_val": bool(beats_ref),
        "beats_reference_test": bool(
            (xgb_test_metrics if best_ml_name == "xgboost" else rf_test_metrics)["macro_F1"]
            > persist_test_metrics["macro_F1"]
        ),
        "best_ml_file": str(chosen_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(chosen_file),
        "artifacts": {
            "spi_params": {"file": "models/spi_params.json", "sha256": sha256_file(SPI_PARAMS_JSON)},
            "random_forest": {"file": "models/drought_rf.joblib", "sha256": sha256_file(rf_path), "params": best_rf_cfg},
            "xgboost": {"file": "models/drought_xgb.json", "sha256": sha256_file(xgb_path), "params": best_xgb_cfg},
        },
        "data_file": "data/processed/m2_drought.parquet",
        "data_hash": sha256_file(M2_PARQUET),
        "features": FEATURE_COLS,
        "target": TARGET_COL,
        "classes": CLASS_NAMES,
        "splits": {
            "train": {"feature_range": "1981-12..2014-09", "target_range": "1982-03..2014-12", "rows": int(len(train))},
            "val": {"feature_range": "2015-01..2019-09", "target_range": "2015-04..2019-12", "rows": int(len(val))},
            "test": {"feature_range": "2020-01..2025-09", "target_range": "2020-04..2025-12", "rows": int(len(test))},
        },
        "val_metrics": candidates_val,
        "test_metrics": {
            "persistence": persist_test_metrics,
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

    summary_out = MODELS_DIR / "m2_drought_eval.json"
    summary_out.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    print(f"\nSaved models and updated {REGISTRY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
