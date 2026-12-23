# API Verification Report

- **Verified at (UTC)**: `2026-12-23T03:45:14.471209+00:00`
- **API Base URL**: `http://127.0.0.1:8000`
- **Role used**: `Admin` (credentials/tokens not printed or stored)
- **Latest complete climate month**: `2026-11` (forecasting rainfall `2026-12`, drought `2027-02`)

## Comparison Table (API vs Independent Recomputation from `data/raw`)

| District | Check | API Value | Recomputed Value | Match | Dates / Notes |
|---|---|---|---|---|---|
| Chennai (`TN-03`) | Climatology normal m=12 (mm) | `131.16` | `131.16` | Yes | data=`2026-11`, target=`2026-12` (no observed value yet) |
| Chennai (`TN-03`) | Rain departure (%) | `-19.95` | `-19.96` | Yes | pred=`104.99` mm |
| Chennai (`TN-03`) | SPI-3 (`as_of=2026-11`) | `-0.47` (`Low`) | `-0.47` (`Low`) | Yes / Yes | data=`2026-11`, target=`2027-02` (no observed value yet) |
| Chennai (`TN-03`) | Rule triggers | `['R2', 'R7']` | `['R2', 'R7']` | Yes | drought_used=`High`, rain_dep=`-19.95` |
| Coimbatore (`TN-04`) | Climatology normal m=12 (mm) | `29.26` | `29.26` | Yes | data=`2026-11`, target=`2026-12` (no observed value yet) |
| Coimbatore (`TN-04`) | Rain departure (%) | `15.61` | `15.61` | Yes | pred=`33.83` mm |
| Coimbatore (`TN-04`) | SPI-3 (`as_of=2026-11`) | `0.2` (`Low`) | `0.2` (`Low`) | Yes / Yes | data=`2026-11`, target=`2027-02` (no observed value yet) |
| Coimbatore (`TN-04`) | Rule triggers | `['R2', 'R5', 'R7']` | `['R2', 'R5', 'R7']` | Yes | drought_used=`High`, rain_dep=`15.61` |
| Erode (`TN-08`) | Climatology normal m=12 (mm) | `36.31` | `36.31` | Yes | data=`2026-11`, target=`2026-12` (no observed value yet) |
| Erode (`TN-08`) | Rain departure (%) | `52.86` | `52.86` | Yes | pred=`55.51` mm |
| Erode (`TN-08`) | SPI-3 (`as_of=2026-11`) | `-0.105` (`Low`) | `-0.105` (`Low`) | Yes / Yes | data=`2026-11`, target=`2027-02` (no observed value yet) |
| Erode (`TN-08`) | Rule triggers | `['R5', 'R7']` | `['R5', 'R7']` | Yes | drought_used=`Low`, rain_dep=`52.86` |

## Additional Module Checks (Availability & Demand)

- Availability (`Mettur`, 7d): value=`2144.2 MCM`, data_date=`2025-05-08`, target_date=`2025-05-15`, is_stale=`True`
- Demand (`Istanbul proxy (ML estimate)`): data_date=`2024-02-18`, target_end=`2024-02-25`, horizons=`7`, is_stale=`True`

## Mismatches

- None (all numeric comparisons and rule trigger sets matched).
