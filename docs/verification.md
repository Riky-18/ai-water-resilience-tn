# API Verification Report

- **Verified at (UTC)**: `2026-12-22T05:54:35.411110+00:00`
- **API Base URL**: `http://127.0.0.1:8000`
- **Role used**: `Admin` (credentials/tokens not printed or stored)

## Comparison Table (API vs Independent Recomputation from `data/raw/power`)

| District | Check | API Value | Recomputed Value | Match | Dates / Notes |
|---|---|---|---|---|---|
| Chennai (`TN-03`) | Dec climatology normal (mm) | `131.16` | `131.16` | Yes | data=`2025-11`, target=`2025-12` |
| Chennai (`TN-03`) | Rain departure (%) | `-28.02` | `-28.02` | Yes | pred=`94.41` mm |
| Chennai (`TN-03`) | SPI-3 (`as_of=2025-09`) | `1.023` (`Low`) | `1.023` (`Low`) | Yes / Yes | data=`2025-09`, target=`2025-12` |
| Chennai (`TN-03`) | SPI-3 (`as_of=2025-12`) | `-0.059` (`Low`) | `-0.059` (`Low`) | Yes / Yes | data=`2025-12`, target=`2026-03` |
| Chennai (`TN-03`) | Rule triggers | `['R7']` | `['R7']` | Yes | drought_used=`Low` |
| Coimbatore (`TN-04`) | Dec climatology normal (mm) | `29.26` | `29.26` | Yes | data=`2025-11`, target=`2025-12` |
| Coimbatore (`TN-04`) | Rain departure (%) | `14.9` | `14.89` | Yes | pred=`33.62` mm |
| Coimbatore (`TN-04`) | SPI-3 (`as_of=2025-09`) | `-0.571` (`Low`) | `-0.571` (`Low`) | Yes / Yes | data=`2025-09`, target=`2025-12` |
| Coimbatore (`TN-04`) | SPI-3 (`as_of=2025-12`) | `-0.115` (`Low`) | `-0.115` (`Low`) | Yes / Yes | data=`2025-12`, target=`2026-03` |
| Coimbatore (`TN-04`) | Rule triggers | `['R5', 'R7']` | `['R5', 'R7']` | Yes | drought_used=`Low` |
| Erode (`TN-08`) | Dec climatology normal (mm) | `36.31` | `36.31` | Yes | data=`2025-11`, target=`2025-12` |
| Erode (`TN-08`) | Rain departure (%) | `34.84` | `34.85` | Yes | pred=`48.97` mm |
| Erode (`TN-08`) | SPI-3 (`as_of=2025-09`) | `-0.01` (`Low`) | `-0.01` (`Low`) | Yes / Yes | data=`2025-09`, target=`2025-12` |
| Erode (`TN-08`) | SPI-3 (`as_of=2025-12`) | `-0.67` (`Low`) | `-0.67` (`Low`) | Yes / Yes | data=`2025-12`, target=`2026-03` |
| Erode (`TN-08`) | Rule triggers | `['R5', 'R7']` | `['R5', 'R7']` | Yes | drought_used=`Low` |

## Drought `as_of` Date Check (App vs Data End Date)

- `data/raw/power/*.csv` and `data/processed/m2_drought.parquet` run through **`2025-12`**.
- **`frontend/pages/02_Overview.py`** and **`frontend/pages/04_Drought.py`** intentionally cap `as_of` at **`2025-09`** (so `target_date = 2025-12`, matching the last month inside the 2025 dataset).
- **`backend/app/services/prediction.py` (`get_recommendations`)** selects `valid['month'].max()` where `spi_3` is non-null, which is **`2025-12`** (forecasting `target_date = 2026-03`).
- Chennai: `Overview`/`Drought` pages pass `as_of=2025-09` (pred=`High`, target=`2025-12`); `get_recommendations()` uses `valid['month'].max()` = `2025-12` (pred=`Low`, target=`2026-03`); recommendations endpoint used drought=`Low`.
- Coimbatore: `Overview`/`Drought` pages pass `as_of=2025-09` (pred=`Low`, target=`2025-12`); `get_recommendations()` uses `valid['month'].max()` = `2025-12` (pred=`Low`, target=`2026-03`); recommendations endpoint used drought=`Low`.
- Erode: `Overview`/`Drought` pages pass `as_of=2025-09` (pred=`Low`, target=`2025-12`); `get_recommendations()` uses `valid['month'].max()` = `2025-12` (pred=`Low`, target=`2026-03`); recommendations endpoint used drought=`Low`.

## Additional Module Checks (Availability & Demand)

- Availability (`Mettur`, 7d): value=`2144.2 MCM`, data_date=`2025-05-08`, target_date=`2025-05-15`, is_stale=`True`
- Demand (`Istanbul proxy (ML estimate)`): data_date=`2024-02-18`, target_end=`2024-02-25`, horizons=`7`, is_stale=`True`

## Mismatches

- None (all numeric comparisons and rule trigger sets matched).
