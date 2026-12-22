# AI for Water Resilience & Smart Resource Management

A decision-support web app for water management in Tamil Nadu (college project, one-day MVP).

## Planned modules
1. Rainfall prediction
2. Drought risk classification (SPI)
3. Water availability prediction
4. Water consumption forecasting
5. Rule-based recommendations

## Status
- [x] Project setup
- [x] Daily weather data download (38 districts, 1981-2025)
- [ ] ML models
- [ ] FastAPI backend with login
- [ ] Streamlit dashboard
- [ ] Testing

## Tech stack
Python, Pandas, scikit-learn, XGBoost, FastAPI, Streamlit

## Data source
NASA POWER daily API. Raw data is not included in this repo.

## Setup (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/ingestion/fetch_power.py
```

## Documentation
See the `docs/` folder.