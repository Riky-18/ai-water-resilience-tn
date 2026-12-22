# AI for Water Resilience & Smart Resource Management

A decision-support web application for water management in Tamil Nadu. Machine learning models estimate rainfall, drought risk, reservoir storage and water demand, and a transparent rule engine turns those estimates into advice.

> **Academic prototype.** Outputs are not official forecasts or drought declarations. Do not use them for real operational, agricultural or safety decisions.

## Problem
Irregular rainfall, rising demand and groundwater stress make water planning difficult. Public data is spread across sources with different units and time steps. This project combines several of those sources into one application.

## Modules

| Module | What it predicts | Data | Status |
|---|---|---|---|
| Rainfall | Next month's rainfall per district (mm) | NASA POWER | Trained |
| Drought | SPI-3 risk class 3 months ahead | Derived from rainfall | **Experimental** |
| Availability | Reservoir live storage, 1 and 4 weeks ahead | tn-water-panels | Trained, **data ends 2025-05-08** |
| Demand | Daily consumption, 1 to 7 days ahead | Istanbul open data | **Istanbul proxy only** |
| Recommendations | Conservation advice | Outputs of other modules | Rules R1-R7 (not ML) |

## Architecture

```mermaid
flowchart TB
    User([User]) --> UI[Streamlit dashboard]
    UI -->|REST / JSON| API[FastAPI backend]
    subgraph Backend
        API --> Auth[Authentication and roles]
        API --> Pred[Prediction services]
        API --> Rules[Rule engine]
    end
    Auth --> DB[(Database)]
    API --> DB
    Pred --> Models[(Verified model files)]
    Sources[Public datasets] --> Pipe[Ingestion and preprocessing]
    Pipe --> Train[Offline training]
    Train --> Models
```

- The dashboard talks only to the API.
- The backend builds model features itself; clients send only identifiers and dates.
- Training runs offline, never during a web request.

## Workflow
1. Download public data and record its source.
2. Aggregate and engineer features using past values only.
3. Split by date (no random shuffling).
4. Compare Random Forest and XGBoost against a simple reference.
5. Select on validation data and run the test set once.
6. Save models with metadata and SHA-256 hashes.
7. Serve predictions through the secured API.

## Results (test data)

| Module | Chosen model | Result | Reference |
|---|---|---|---|
| Rainfall | Random Forest | RMSE 67.00 mm | Climatology 69.15 mm |
| Drought | XGBoost | Macro F1 0.32, High recall 0.18 | Persistence 0.35, 0.00 |
| Availability, 1 week | Random Forest | MAE 16.66 MCM | Persistence 22.72 MCM |
| Availability, 4 weeks | Random Forest | MAE 64.30 MCM | Persistence 82.62 MCM |
| Demand, 1-7 day mean | XGBoost (day 1), Random Forest (days 2-7) | Random Forest WAPE 3.13% | Seasonal naive 3.09% |

**Honest reading**
- Rainfall is only slightly better than the long-term average.
- Drought does not beat the reference on macro F1. It catches some High events that the reference misses, with many false alarms.
- Availability improves clearly on the reference.
- Demand is mixed: lower RMSE than the reference, but slightly higher average WAPE.

## Security
- Passwords are hashed with Argon2id.
- Short-lived access tokens and rotating refresh tokens.
- Role-based access: General, Water Authority, Admin.
- Public registration creates General accounts only.
- Rate limiting, input validation and audit logging.
- Model files are integrity-checked before loading.
- Secrets are kept outside the repository.

## Tech stack
Python, Pandas, NumPy, scikit-learn, XGBoost, FastAPI, SQLAlchemy, SQLite (MVP; PostgreSQL planned), Streamlit, Plotly, Pytest.

## Project structure
```
backend/    API, authentication, security, database
frontend/   Streamlit dashboard
src/        ingestion, preprocessing, training, rules
tests/      unit, ML leakage, API and security tests
scripts/    admin setup
docs/       project documentation
data/       datasets (mostly not committed)
models/     trained models (not committed)
```

## Setup (Windows)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/ingestion/fetch_power.py
python src/ingestion/download_reservoir.py
python src/ingestion/download_demand.py

python src/preprocessing/features.py
python src/training/train_rainfall.py
python src/training/train_drought.py
python src/training/train_availability.py
python src/training/train_demand.py

copy .env.example .env
python scripts/create_admin.py
```
Before starting, set a long random `JWT_SECRET` in `.env`. Never commit `.env`.

## Run
```powershell
python -m uvicorn backend.app.main:app --reload
$env:PYTHONPATH="."
streamlit run frontend/Home.py
```
Run the two commands in separate terminals.

## Tests
```powershell
python -m pytest -q
```

## Limitations
- Weather data is gridded (about 0.5 degree) and is not IMD station data.
- Districts are represented by their headquarters location.
- Reservoir data is stale and covers only some reservoirs.
- No public Tamil Nadu daily consumption data was found.
- The recommendation thresholds need expert review.
- Local MVP only; not hardened for public deployment.

## Data sources
- NASA POWER daily meteorology
- `nameissakthi/tn-water-panels` on Hugging Face
- Istanbul municipal water data (via a public Kaggle mirror)

Each dataset keeps its own licence and terms. Check them before any reuse.

## Usage terms
Copyright (c) 2026. All rights reserved. This repository is shared for academic review only. Copying, redistribution or commercial use of the code requires the author's written permission.