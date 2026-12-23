# Model Evaluation Results (`reports/RESULTS.md`)

> Generated directly from **saved models** verified via SHA-256 against `models/registry.json`. No models were retrained and no splits were changed.

## Summary Metrics Table (Untouched Test Sets)

| Module | Horizon / Target | Reference | Best ML (Chosen on Val) | Reference Score | Chosen ML Test Score | Plain-English Verdict |
|---|---|---|---|---|---|---|
| **1. Rainfall** | Next month (`t+1`, mm) | Climatology | Random Forest | RMSE `69.15`, MAE `43.96` | RMSE `67.00`, MAE `43.24`, R² `0.473` | Beats climatology slightly (`+3.1%` RMSE skill); monthly rain remains hard to predict. |
| **2. Drought** *(experimental)* | SPI-3 class at `t+3` | Persistence | XGBoost (balanced) | Macro F1 `0.354`, High recall `0.000` | Macro F1 `0.322`, High recall `0.177` | **Weak overall:** lower macro F1 than persistence due to false alarms, but catches 9/51 rare High-drought cases vs 0/51. |
| **3. Availability** *(stale: ends 2025-05-08)* | Live storage `t+1` week (MCM) | Persistence | Random Forest | MAE `22.72`, RMSE `80.23` | MAE `16.66`, RMSE `65.22`, R² `0.989` | Strong improvement over persistence (`+18.7%` RMSE skill); note data ends 8 May 2025. |
| **3. Availability** *(stale: ends 2025-05-08)* | Live storage `t+4` weeks (MCM) | Persistence | Random Forest | MAE `82.62`, RMSE `232.85` | MAE `64.30`, RMSE `191.90`, R² `0.907` | Clear improvement over persistence (`+17.6%` RMSE skill) despite 4-week lag uncertainty. |
| **4. Demand** *(Istanbul proxy — NOT Tamil Nadu)* | Daily `t+1..t+7` mean (`m³/day`) | Seasonal naive | XGB (`t+1`), RF (`t+2..t+7`) | RMSE `142,233`, WAPE `3.09%` | RF RMSE `132,063`, WAPE `3.13%` | Lower RMSE than seasonal naive (`+7.2%` skill), but slightly worse average WAPE on days `t+2..t+7`; **proxy only**. |

---

## 1. Rainfall Prediction (Module 1, Test: 2020–2025)

![Rainfall Actual vs Predicted](01_rainfall_actual_vs_pred.png)

Random Forest tracks the seasonal monsoon cycle well but struggles with sharp extreme-rain peaks.

![Rainfall RMSE vs Climatology](01_rainfall_rmse_vs_clim.png)

Random Forest lowers test RMSE from `69.15` to `67.00 mm/month` (`+3.11%` skill over climatology) — a modest real-world gain.

---

## 2. Drought Risk Classification — Experimental (Module 2, Test: 2020–2025, 3-Month Gap)

![Drought Confusion Matrix](02_drought_confusion_matrix.png)

Balanced weighting pushes XGBoost to flag many dry alarms, causing false positives in a mostly wet 2020–2025 test period (only 51 High-drought rows).

![Drought Metrics vs Persistence](02_drought_metrics_vs_persistence.png)

Neither ML model beat persistence on macro F1 (`0.322` / `0.337` vs `0.354`), though persistence caught `0` High-drought events while XGBoost caught `9/51` (`17.7%`).

---

## 3. Reservoir Water Availability — Stale Data (Module 3, Test: 70/15/15 Split)

![Availability Actual vs Predicted](03_availability_actual_vs_pred.png)

Predicted live storage closely follows actual weekly storage at 1 week, with expected wider spread at 4 weeks.

![Availability MAE vs Persistence](03_availability_mae_vs_persistence.png)

Random Forest cuts MAE from `22.72` to `16.66 MCM` at 1 week and from `82.62` to `64.30 MCM` at 4 weeks (data ends `2025-05-08`).

---

## 4. Water Demand — Istanbul Proxy (Module 4, Test: 70/15/15 Split)

> **Proxy Warning:** Trained on Istanbul municipal data (`m³/day`). Must **not** be presented as a Tamil Nadu demand forecast.

![Demand Actual vs Predicted (Istanbul Proxy)](04_demand_actual_vs_pred_istanbul_proxy.png)

The `t+1` model closely follows daily demand swings and weekly seasonality on the Istanbul test period.

![Demand WAPE per Day vs Seasonal Naive (Istanbul Proxy)](04_demand_wape_per_day_istanbul_proxy.png)

Only `t+1` beats seasonal naive on WAPE (`2.76%` vs `3.09%`); for `t+2..t+7`, ML WAPE is slightly higher (`3.10%–3.28%` vs `3.09%`).

---

## Registry Metric Cross-Check

- **All recomputed test metrics matched `models/registry.json`** (0 mismatches).
