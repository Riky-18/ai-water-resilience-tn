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

---

## 5. 2026 Prospective Check (Out-of-Sample, No Retraining)

> Evaluated on complete 2026 months (`2026-01..2026-11`, ≥90% valid days; incomplete `2026-12` excluded, never filled). Models, splits, training climatology, and 2020–2025 test metrics are **unchanged**.

![2026 Prospective Rainfall Check](05_rainfall_2026_check.png)

Overall 2026 RMSE: Random Forest `44.97` vs Climatology `45.85` mm/month (MAE `31.42` vs `33.22`, skill `+0.019`).

| Month | Districts | Actual Mean (mm) | RF Pred Mean (mm) | Clim Mean (mm) | RF MAE | Clim MAE | RF RMSE | Clim RMSE | Skill vs Clim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2026-01` | 38 | 38.50 | 18.50 | 16.10 | 21.42 | 23.84 | 25.65 | 27.72 | +0.075 |
| `2026-02` | 38 | 6.18 | 12.53 | 14.56 | 10.47 | 11.63 | 14.39 | 14.16 | -0.017 |
| `2026-03` | 38 | 20.42 | 17.78 | 17.72 | 7.98 | 7.91 | 9.49 | 9.54 | +0.006 |
| `2026-04` | 38 | 17.89 | 40.46 | 43.07 | 22.59 | 25.18 | 30.55 | 32.71 | +0.066 |
| `2026-05` | 38 | 86.84 | 79.70 | 74.77 | 15.93 | 19.12 | 18.70 | 22.12 | +0.155 |
| `2026-06` | 38 | 64.16 | 85.57 | 87.34 | 26.51 | 34.32 | 36.80 | 56.93 | +0.354 |
| `2026-07` | 38 | 22.32 | 74.50 | 86.15 | 52.18 | 63.84 | 54.54 | 67.77 | +0.195 |
| `2026-08` | 38 | 91.61 | 93.94 | 92.76 | 27.44 | 27.48 | 31.63 | 30.35 | -0.042 |
| `2026-09` | 38 | 89.41 | 102.18 | 125.73 | 20.65 | 36.70 | 25.66 | 45.00 | +0.430 |
| `2026-10` | 38 | 205.75 | 209.75 | 188.01 | 38.93 | 26.62 | 46.21 | 32.56 | -0.419 |
| `2026-11` | 38 | 86.40 | 187.91 | 175.20 | 101.51 | 88.80 | 109.00 | 93.08 | -0.171 |
| **Overall** | **418** | **66.32** | **83.89** | **83.76** | **31.42** | **33.22** | **44.97** | **45.85** | **+0.019** |
