# AI for Water Resilience & Smart Resource Management (MVP)

Decision-support web application for Tamil Nadu water management combining four ML pipelines, an explainable rule engine (`R1`–`R7`), and a secured FastAPI backend.

## Database Note (MVP)
The MVP backend uses **SQLite via SQLAlchemy** by default (`DATABASE_URL=sqlite:///./water_resilience.db`) for rapid local setup. To switch to **PostgreSQL**, set `DATABASE_URL` in `.env` (for example `postgresql+psycopg://user:password@localhost:5432/water_resilience`).

## Setup & Run (Backend)
```powershell
copy .env.example .env
# Edit .env and set a strong JWT_SECRET
.\.venv\Scripts\python.exe scripts\create_admin.py
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

## Testing
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Module Caveats
- **Drought (`m2_drought`)**: Marked **experimental** — balanced weighting improved High-drought recall (`0.1765` vs `0.0000` persistence) on 2020–2025 test data, but macro F1 was slightly below persistence.
- **Availability (`m3_availability`)**: Uses weekly live storage from `nameissakthi/tn-water-panels` ending `2025-05-08` (flagged as **stale** in API responses).
- **Demand (`m4_demand`)**: Labelled **`Istanbul proxy`** — built from Istanbul municipal open data (`m³/day`) and **must not be presented as a Tamil Nadu forecast**.
