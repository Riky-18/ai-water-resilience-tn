"""Server-side feature lookup, SHA-256 verified model inference, and recommendations.

Clients send only identifiers and dates — never raw model features.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config import get_settings
from backend.app.security.integrity import load_registry, load_verified_model
from src.recommendation.rules import RecommendationContext, recommend

CLASS_NAMES = ["Low", "Medium", "High"]


class NotFoundDomainError(LookupError):
    """Raised when a requested district/reservoir/date is unavailable."""


def compute_inputs_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ModelService:
    """Lazy-cached inference service verifying SHA-256 before loading every model."""

    def __init__(self) -> None:
        self._models: dict[str, Any] = {}
        self._registry: dict[str, Any] | None = None
        self._clim: dict[str, Any] | None = None
        self._m1_df: pd.DataFrame | None = None
        self._m2_df: pd.DataFrame | None = None
        self._m3_df: pd.DataFrame | None = None
        self._m4_df: pd.DataFrame | None = None

    def _get_registry(self) -> dict[str, Any]:
        if self._registry is None:
            self._registry = load_registry()
        return self._registry

    def _get_model(self, cache_key: str, rel_file: str, sha256: str, algorithm: str, *, is_classifier: bool = False) -> Any:
        if cache_key not in self._models:
            self._models[cache_key] = load_verified_model(
                rel_file=rel_file,
                expected_sha256=sha256,
                algorithm=algorithm,
                is_classifier=is_classifier,
            )
        return self._models[cache_key]

    def _get_climatology(self) -> dict[str, Any]:
        if self._clim is None:
            path = get_settings().model_dir_path / "rainfall_climatology.json"
            self._clim = json.loads(path.read_text(encoding="utf-8"))["values"]
        return self._clim

    def _get_m1(self) -> pd.DataFrame:
        if self._m1_df is None:
            ext_path = get_settings().processed_dir_path / "m1_rainfall_extended.parquet"
            path = ext_path if ext_path.exists() else (get_settings().processed_dir_path / "m1_rainfall.parquet")
            df = pd.read_parquet(path)
            df["month"] = pd.to_datetime(df["month"])
            df["target_month"] = pd.to_datetime(df["target_month"])
            self._m1_df = df
        return self._m1_df

    def _get_m2(self) -> pd.DataFrame:
        if self._m2_df is None:
            ext_path = get_settings().processed_dir_path / "m2_drought_extended.parquet"
            path = ext_path if ext_path.exists() else (get_settings().processed_dir_path / "m2_drought.parquet")
            df = pd.read_parquet(path)
            df["month"] = pd.to_datetime(df["month"])
            df["target_month"] = pd.to_datetime(df["target_month"])
            self._m2_df = df
        return self._m2_df

    def get_freshness(self) -> dict[str, str]:
        m1 = self._get_m1()
        latest_ts = m1.loc[m1["rain_mm"].notna(), "month"].max()
        rain_target_ts = latest_ts + pd.DateOffset(months=1)
        drought_target_ts = latest_ts + pd.DateOffset(months=3)
        return {
            "latest_complete_month": latest_ts.strftime("%Y-%m"),
            "latest_rain_forecast_month": rain_target_ts.strftime("%Y-%m"),
            "latest_drought_forecast_month": drought_target_ts.strftime("%Y-%m"),
        }

    def _get_m3(self) -> pd.DataFrame:
        if self._m3_df is None:
            df = pd.read_parquet(get_settings().processed_dir_path / "m3_reservoir_weekly.parquet")
            df["week_ending"] = pd.to_datetime(df["week_ending"])
            self._m3_df = df
        return self._m3_df

    def _get_m4(self) -> pd.DataFrame:
        if self._m4_df is None:
            df = pd.read_parquet(get_settings().processed_dir_path / "m4_demand_daily_istanbul_proxy.parquet")
            df["date"] = pd.to_datetime(df["date"])
            self._m4_df = df
        return self._m4_df

    def predict_rainfall(self, district_id: str, target_month: str) -> dict[str, Any]:
        reg = self._get_registry()["models"]["m1_rainfall"]
        df = self._get_m1()
        target_ts = pd.Timestamp(f"{target_month}-01")
        feature_ts = target_ts - pd.DateOffset(months=1)
        sub = df[(df["district_id"] == district_id) & (df["month"] == feature_ts)]
        if sub.empty:
            raise NotFoundDomainError(
                f"No server-side feature row available for {district_id} target_month={target_month} (needs data for {feature_ts:%Y-%m})"
            )
        row = sub.iloc[0]
        feat_cols = reg["features"]
        if row[feat_cols].isna().any():
            raise NotFoundDomainError(
                f"Insufficient lag history for {district_id} target_month={target_month}"
            )

        X = row[feat_cols].to_numpy(dtype=float).reshape(1, -1)
        model = self._get_model(
            "m1_rainfall",
            reg["best_ml_file"],
            reg["sha256"],
            reg["best_ml_algorithm"],
        )
        pred_mm = float(np.clip(model.predict(X)[0], 0.0, None))
        clim_val = self._get_climatology()[district_id][str(int(target_ts.month))]
        dep_pct = ((pred_mm - clim_val) / clim_val * 100.0) if clim_val > 0 else None
        latest_obs = self.get_freshness()["latest_complete_month"]
        is_future = target_month > latest_obs
        note = (
            "Monthly rainfall a month ahead is difficult to forecast; skill vs climatology "
            "is modest (+0.24% val / +3.11% test RMSE)."
        )
        if is_future:
            note = f"Forecast — no observed value yet for {target_month}. " + note

        return {
            "module": "m1_rainfall",
            "label": "ML estimate",
            "model_version": reg["version"],
            "algorithm": reg["best_ml_algorithm"],
            "status": reg["status"],
            "location_id": district_id,
            "data_date": row["month"].strftime("%Y-%m"),
            "target_date": target_month,
            "unit": "mm/month",
            "value": round(pred_mm, 2),
            "is_stale": False,
            "limitation_note": note,
            "details": {
                "district_normal_mm": round(float(clim_val), 2),
                "departure_pct": round(float(dep_pct), 2) if dep_pct is not None else None,
                "is_future_forecast": is_future,
            },
        }

    def predict_drought(self, district_id: str, as_of: str) -> dict[str, Any]:
        reg = self._get_registry()["models"]["m2_drought"]
        df = self._get_m2()
        as_of_ts = pd.Timestamp(f"{as_of}-01")
        sub = df[(df["district_id"] == district_id) & (df["month"] == as_of_ts)]
        if sub.empty:
            raise NotFoundDomainError(f"No drought feature row for {district_id} as_of={as_of}")
        row = sub.iloc[0]
        feat_cols = reg["features"]
        if row[feat_cols].isna().any():
            raise NotFoundDomainError(f"Insufficient SPI history for {district_id} as_of={as_of}")

        X = row[feat_cols].to_numpy(dtype=float).reshape(1, -1)
        model = self._get_model(
            "m2_drought",
            reg["best_ml_file"],
            reg["sha256"],
            reg["best_ml_algorithm"],
            is_classifier=True,
        )
        probs = model.predict_proba(X)[0]
        pred_idx = int(np.argmax(probs))
        target_ts = as_of_ts + pd.DateOffset(months=3)
        target_ym = target_ts.strftime("%Y-%m")
        latest_obs = self.get_freshness()["latest_complete_month"]
        is_future = target_ym > latest_obs
        note = (
            "Experimental - low reliability: in 2020-2025 tests only 9 of 364 High alerts were correct. "
            "Meteorological SPI-3 drought risk only (not an official declaration)."
        )
        if is_future:
            note = f"Forecast — no observed value yet for {target_ym}. " + note

        return {
            "module": "m2_drought",
            "label": "ML estimate (experimental)",
            "model_version": reg["version"],
            "algorithm": reg["best_ml_algorithm"],
            "status": "experimental",
            "location_id": district_id,
            "data_date": as_of_ts.strftime("%Y-%m"),
            "target_date": target_ym,
            "unit": "SPI-3 drought class (t+3)",
            "value": CLASS_NAMES[pred_idx],
            "is_stale": False,
            "limitation_note": note,
            "details": {
                "probabilities": {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, probs)},
                "current_spi3": round(float(row["spi_3"]), 3),
                "current_class": row["spi3_class"],
                "is_future_forecast": is_future,
            },
        }

    def predict_availability(self, system_id: str, horizon_days: int = 7) -> dict[str, Any]:
        h_key = "h1_weeks" if horizon_days == 7 else "h4_weeks"
        h_weeks = 1 if horizon_days == 7 else 4
        reg_mod = self._get_registry()["models"]["m3_availability"]
        reg_h = reg_mod["horizons"][h_key]

        included = reg_h["included_reservoirs"]
        # Match case-insensitively
        matched = next((r for r in included if r.lower() == system_id.strip().lower()), None)
        if matched is None:
            raise NotFoundDomainError(
                f"Unknown or unsupported reservoir '{system_id}'. Supported: {included}"
            )

        raw_df = self._get_m3()
        df = raw_df[raw_df["reservoir"] == matched].sort_values("week_ending").reset_index(drop=True)
        if len(df) < 13:
            raise NotFoundDomainError(f"Insufficient history for reservoir '{matched}'")

        latest = df.iloc[-1]
        data_date = latest["week_ending"]
        target_date = data_date + pd.Timedelta(weeks=h_weeks)
        age_days = (date.today() - data_date.date()).days
        is_stale = age_days > 30

        # Build features identically to train_availability.py
        shifted = df["storage_mcm"].shift(1)
        lag_1 = float(df["storage_mcm"].iloc[-2])
        lag_2 = float(df["storage_mcm"].iloc[-3])
        lag_4 = float(df["storage_mcm"].iloc[-5])
        lag_8 = float(df["storage_mcm"].iloc[-9])
        lag_12 = float(df["storage_mcm"].iloc[-13])
        roll_mean_4 = float(shifted.iloc[-4:].mean())
        roll_mean_12 = float(shifted.iloc[-12:].mean())
        storage_mcm = float(latest["storage_mcm"])
        diff_1 = storage_mcm - lag_1

        iso_week = float(data_date.isocalendar().week)
        month = float(data_date.month)
        feat_map = {
            "storage_mcm": storage_mcm,
            "lag_1": lag_1,
            "lag_2": lag_2,
            "lag_4": lag_4,
            "lag_8": lag_8,
            "lag_12": lag_12,
            "roll_mean_4": roll_mean_4,
            "roll_mean_12": roll_mean_12,
            "diff_1": diff_1,
            "week_sin": float(np.sin(2.0 * np.pi * iso_week / 52.1775)),
            "week_cos": float(np.cos(2.0 * np.pi * iso_week / 52.1775)),
            "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
            "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
        }
        for r in included:
            feat_map[f"res_{r}"] = 1.0 if r == matched else 0.0

        X = np.array([[feat_map[c] for c in reg_h["features"]]], dtype=float)
        model = self._get_model(
            f"m3_availability_{h_key}",
            reg_h["best_ml_file"],
            reg_h["sha256"],
            reg_h["best_ml_algorithm"],
        )
        delta_pred = float(model.predict(X)[0])
        upper = float(reg_h["train_max_storage_mcm"][matched])
        pred_mcm = float(np.clip(storage_mcm + delta_pred, 0.0, upper))
        pct_of_observed_max = (pred_mcm / upper * 100.0) if upper > 0 else None

        return {
            "module": "m3_availability",
            "label": "ML estimate",
            "model_version": reg_mod["version"],
            "algorithm": reg_h["best_ml_algorithm"],
            "status": reg_mod["status"],
            "location_id": matched,
            "data_date": data_date.strftime("%Y-%m-%d"),
            "target_date": target_date.strftime("%Y-%m-%d"),
            "unit": "MCM",
            "value": round(pred_mcm, 2),
            "is_stale": is_stale,
            "limitation_note": (
                f"STALE DATA: Reservoir panel ends on {data_date:%Y-%m-%d} ({age_days} days old). "
                "Live storage only; no inflow/outflow columns in source. Percentage is relative to "
                "observed training max storage, not official dam full capacity."
            ),
            "details": {
                "horizon_weeks": h_weeks,
                "current_storage_mcm": round(storage_mcm, 2),
                "predicted_delta_mcm": round(delta_pred, 2),
                "observed_train_max_mcm": round(upper, 2),
                "pct_of_observed_max": round(float(pct_of_observed_max), 2) if pct_of_observed_max is not None else None,
                "data_age_days": int(age_days),
            },
        }

    def predict_demand(self, zone_id: str, as_of: str | None = None) -> dict[str, Any]:
        reg_mod = self._get_registry()["models"]["m4_demand"]
        df = self._get_m4().sort_values("date").reset_index(drop=True)
        if as_of:
            target_ts = pd.Timestamp(as_of)
            sub = df[df["date"] <= target_ts]
            if sub.empty:
                raise NotFoundDomainError(f"No demand data on or before {as_of}")
            idx = int(sub.index[-1])
        else:
            idx = int(len(df) - 1)

        if idx < 30:
            raise NotFoundDomainError("Insufficient lag history for demand forecast")

        base_row = df.iloc[idx]
        data_date = base_row["date"]
        demand_t = float(base_row["demand_m3"])
        lag_1 = float(df.iloc[idx - 1]["demand_m3"])
        lag_2 = float(df.iloc[idx - 2]["demand_m3"])
        lag_7 = float(df.iloc[idx - 7]["demand_m3"])
        lag_14 = float(df.iloc[idx - 14]["demand_m3"])
        lag_28 = float(df.iloc[idx - 28]["demand_m3"])
        roll_mean_7 = float(df.iloc[idx - 7 : idx]["demand_m3"].mean())
        roll_mean_30 = float(df.iloc[idx - 30 : idx]["demand_m3"].mean())

        forecasts = []
        for h in range(1, 8):
            h_info = reg_mod["horizons"][f"h{h}_days"]
            t_date = data_date + pd.Timedelta(days=h)
            snaive_idx = idx + h - 7
            snaive_val = float(df.iloc[snaive_idx]["demand_m3"])
            weekday = float(t_date.day_of_week)
            is_weekend = 1.0 if weekday >= 5 else 0.0
            month = float(t_date.month)
            doy = float(t_date.day_of_year)

            X = np.array(
                [[
                    demand_t,
                    lag_1,
                    lag_2,
                    lag_7,
                    lag_14,
                    lag_28,
                    roll_mean_7,
                    roll_mean_30,
                    weekday,
                    is_weekend,
                    float(np.sin(2.0 * np.pi * month / 12.0)),
                    float(np.cos(2.0 * np.pi * month / 12.0)),
                    float(np.sin(2.0 * np.pi * doy / 365.25)),
                    float(np.cos(2.0 * np.pi * doy / 365.25)),
                ]],
                dtype=float,
            )
            model = self._get_model(
                f"m4_demand_h{h}",
                h_info["best_ml_file"],
                h_info["sha256"],
                h_info["best_ml_algorithm"],
            )
            delta_pred = float(model.predict(X)[0])
            pred_val = float(np.clip(snaive_val + delta_pred, 0.0, None))
            forecasts.append(
                {
                    "horizon_day": h,
                    "target_date": t_date.strftime("%Y-%m-%d"),
                    "predicted_m3": round(pred_val, 2),
                    "seasonal_naive_m3": round(snaive_val, 2),
                    "algorithm": h_info["best_ml_algorithm"],
                }
            )

        mean_pred = float(np.mean([f["predicted_m3"] for f in forecasts]))
        change_vs_30d_pct = ((mean_pred - roll_mean_30) / roll_mean_30 * 100.0) if roll_mean_30 > 0 else None
        age_days = (date.today() - data_date.date()).days

        return {
            "module": "m4_demand",
            "label": "Istanbul proxy (ML estimate)",
            "model_version": reg_mod["version"],
            "algorithm": "direct_multi_horizon (XGB t+1, RF t+2..t+7)",
            "status": reg_mod["status"],
            "location_id": zone_id,
            "data_date": data_date.strftime("%Y-%m-%d"),
            "target_date": forecasts[-1]["target_date"],
            "unit": "m3/day",
            "value": forecasts,
            "is_stale": age_days > 30,
            "limitation_note": (
                "ISTANBUL PROXY ONLY: Built from Istanbul municipal open data (IBB / Kaggle mirror). "
                "MUST NOT be presented as a Tamil Nadu demand forecast."
            ),
            "details": {
                "proxy_label": "Istanbul proxy",
                "rolling_30d_mean_m3": round(roll_mean_30, 2),
                "mean_7d_forecast_m3": round(mean_pred, 2),
                "change_vs_30d_pct": round(float(change_vs_30d_pct), 2) if change_vs_30d_pct is not None else None,
            },
        }

    def get_recommendations(
        self,
        district_id: str,
        *,
        target_month: str | None = None,
        system_id: str | None = None,
        agricultural: bool | None = None,
        gw_category: str | None = None,
    ) -> dict[str, Any]:
        # Gather latest available server-side signals; leave missing inputs as None (never 0)
        rain_dep = None
        drought_cls = None
        storage_pct = None
        demand_chg = None
        stale = False

        try:
            m1_df = self._get_m1()
            if target_month is None:
                valid = m1_df[(m1_df["district_id"] == district_id) & m1_df["rain_mm"].notna()]
                if not valid.empty:
                    latest_feat = valid["month"].max()
                    target_month = (latest_feat + pd.DateOffset(months=1)).strftime("%Y-%m")
            if target_month:
                rain_res = self.predict_rainfall(district_id, target_month)
                rain_dep = rain_res["details"].get("departure_pct")
        except NotFoundDomainError:
            rain_dep = None

        try:
            m2_df = self._get_m2()
            valid = m2_df[(m2_df["district_id"] == district_id) & m2_df["spi_3"].notna()]
            if not valid.empty:
                latest_row = valid.sort_values("month").iloc[-1]
                # Use CURRENT observed SPI-3 class from data, NOT the low-reliability ML forecast
                drought_cls = None if pd.isna(latest_row["spi3_class"]) else str(latest_row["spi3_class"])
        except NotFoundDomainError:
            drought_cls = None

        if system_id:
            try:
                avail_res = self.predict_availability(system_id, horizon_days=7)
                storage_pct = avail_res["details"].get("pct_of_observed_max")
                stale = stale or bool(avail_res["is_stale"])
            except NotFoundDomainError:
                storage_pct = None

        ctx = RecommendationContext(
            rain_departure_pct=rain_dep,
            drought=drought_cls,
            storage_pct=storage_pct,
            demand_change_pct=demand_chg,  # Not populated from Istanbul proxy for TN districts!
            gw_category=gw_category,
            agricultural=agricultural,
            stale=stale,
        )
        cards = recommend(ctx)
        return {
            "district_id": district_id,
            "system_id": system_id,
            "label": "Rule-based advice",
            "context_used": {
                "rain_departure_pct": rain_dep,
                "drought": drought_cls,
                "drought_source": "current observed SPI-3 class (not ML forecast)",
                "storage_pct": storage_pct,
                "demand_change_pct": demand_chg,
                "gw_category": gw_category,
                "agricultural": agricultural,
                "stale": stale,
                "missing_inputs": ctx.missing_inputs,
            },
            "recommendations": cards,
        }

    def get_climate_history(
        self,
        district_id: str,
        *,
        start_year: int = 2015,
        end_year: int = 2025,
    ) -> dict[str, Any]:
        df = self._get_m2()
        sub = df[
            (df["district_id"] == district_id)
            & (df["month"].dt.year >= start_year)
            & (df["month"].dt.year <= end_year)
        ].sort_values("month")
        if sub.empty:
            raise NotFoundDomainError(
                f"No historical climate data for {district_id} in {start_year}..{end_year}"
            )

        rows = []
        for _, r in sub.iterrows():
            rows.append(
                {
                    "month": r["month"].strftime("%Y-%m"),
                    "month_num": int(r["month_num"]),
                    "rain_mm": None if pd.isna(r["rain_mm"]) else round(float(r["rain_mm"]), 2),
                    "rain_clim_mm": None if pd.isna(r["rain_clim_mm"]) else round(float(r["rain_clim_mm"]), 2),
                    "T2M_mean": None if pd.isna(r["T2M_mean"]) else round(float(r["T2M_mean"]), 2),
                    "RH2M_mean": None if pd.isna(r["RH2M_mean"]) else round(float(r["RH2M_mean"]), 2),
                    "PS_mean": None if pd.isna(r["PS_mean"]) else round(float(r["PS_mean"]), 2),
                    "WS10M_mean": None if pd.isna(r["WS10M_mean"]) else round(float(r["WS10M_mean"]), 2),
                    "spi_3": None if pd.isna(r["spi_3"]) else round(float(r["spi_3"]), 3),
                    "spi3_class": None if pd.isna(r["spi3_class"]) else str(r["spi3_class"]),
                }
            )
        return {
            "district_id": district_id,
            "start_year": start_year,
            "end_year": end_year,
            "data_source": "NASA POWER (monthly aggregated)",
            "rows": rows,
        }

    def get_reservoir_history(self, system_id: str, *, weeks: int = 104) -> dict[str, Any]:
        reg_h = self._get_registry()["models"]["m3_availability"]["horizons"]["h1_weeks"]
        included = reg_h["included_reservoirs"]
        matched = next((r for r in included if r.lower() == system_id.strip().lower()), None)
        if matched is None:
            raise NotFoundDomainError(f"Unknown reservoir '{system_id}'. Supported: {included}")

        raw_df = self._get_m3()
        df = raw_df[raw_df["reservoir"] == matched].sort_values("week_ending").tail(weeks)
        end_date = df["week_ending"].max()
        age_days = (date.today() - end_date.date()).days
        return {
            "system_id": matched,
            "supported_reservoirs": included,
            "unit": "MCM",
            "data_end_date": end_date.strftime("%Y-%m-%d"),
            "is_stale": age_days > 30,
            "data_age_days": int(age_days),
            "rows": [
                {
                    "week_ending": r["week_ending"].strftime("%Y-%m-%d"),
                    "storage_mcm": None if pd.isna(r["storage_mcm"]) else round(float(r["storage_mcm"]), 2),
                }
                for _, r in df.iterrows()
            ],
        }

    def get_demand_history(self, *, days: int = 90) -> dict[str, Any]:
        df = self._get_m4().sort_values("date").tail(days)
        end_date = df["date"].max()
        age_days = (date.today() - end_date.date()).days
        return {
            "label": "Istanbul proxy",
            "warning": "Istanbul municipal proxy only. MUST NOT be presented as Tamil Nadu demand.",
            "unit": "m3/day",
            "data_end_date": end_date.strftime("%Y-%m-%d"),
            "is_stale": age_days > 30,
            "rows": [
                {
                    "date": r["date"].strftime("%Y-%m-%d"),
                    "demand_m3": None if pd.isna(r["demand_m3"]) else round(float(r["demand_m3"]), 2),
                }
                for _, r in df.iterrows()
            ],
        }


@lru_cache
def get_model_service() -> ModelService:
    return ModelService()
