"""Extend monthly feature tables with complete 2026 months ONLY.

Does NOT modify:
  - data/processed/master_district_month.parquet (1981-2025)
  - data/processed/m1_rainfall.parquet (1981-2025)
  - data/processed/m2_drought.parquet (1981-2025)
  - models/rainfall_climatology.json (fit on 1981-2014 only)
  - models/spi_params.json (fit on 1981-2014 only)

Writes separate extended files:
  - data/processed/m1_rainfall_extended.parquet
  - data/processed/m2_drought_extended.parquet
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.features import build_drought_features, build_rainfall_features, slugify

DISTRICTS_CSV = PROJECT_ROOT / "data" / "external" / "districts.csv"
POWER_2026_DIR = PROJECT_ROOT / "data" / "raw" / "power_2026"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

POWER_PARAMS = ["PRECTOTCORR", "T2M", "RH2M", "PS", "WS10M"]
MISSING_SENTINEL = -999.0
MIN_VALID_DAY_FRACTION = 0.90


def aggregate_complete_2026_months(districts: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    frames = []
    excluded_months: set[str] = set()
    for _, d in districts.iterrows():
        path = POWER_2026_DIR / f"{slugify(d['name'])}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing 2026 raw file: {path}")
        text = path.read_text(encoding="utf-8")
        body = text.split("-END HEADER-", maxsplit=1)[1].strip()
        daily = pd.read_csv(io.StringIO(body))
        daily["date"] = pd.to_datetime(
            daily["YEAR"].astype(int).astype(str) + daily["DOY"].astype(int).astype(str).str.zfill(3),
            format="%Y%j",
        )
        for col in POWER_PARAMS:
            daily[col] = pd.to_numeric(daily[col], errors="coerce").replace(MISSING_SENTINEL, np.nan)
        daily["month"] = daily["date"].values.astype("datetime64[M]")
        daily["days_in_month"] = daily["date"].dt.days_in_month

        monthly = daily.groupby("month", as_index=False).agg(
            rain_mm=("PRECTOTCORR", "sum"),
            rain_valid_days=("PRECTOTCORR", "count"),
            t2m_valid_days=("T2M", "count"),
            rh2m_valid_days=("RH2M", "count"),
            ps_valid_days=("PS", "count"),
            ws10m_valid_days=("WS10M", "count"),
            days_in_month=("days_in_month", "first"),
            T2M_mean=("T2M", "mean"),
            RH2M_mean=("RH2M", "mean"),
            PS_mean=("PS", "mean"),
            WS10M_mean=("WS10M", "mean"),
        )
        min_valid = monthly[
            ["rain_valid_days", "t2m_valid_days", "rh2m_valid_days", "ps_valid_days", "ws10m_valid_days"]
        ].min(axis=1)
        is_complete = (min_valid / monthly["days_in_month"]) >= MIN_VALID_DAY_FRACTION
        for m_ts in monthly.loc[~is_complete, "month"]:
            excluded_months.add(pd.Timestamp(m_ts).strftime("%Y-%m"))

        kept = monthly.loc[is_complete, ["month", "rain_mm", "rain_valid_days", "days_in_month", "T2M_mean", "RH2M_mean", "PS_mean", "WS10M_mean"]].copy()
        kept["district_id"] = d["district_id"]
        kept["district_name"] = d["name"]
        kept["latitude"] = float(d["latitude"])
        kept["longitude"] = float(d["longitude"])
        kept["month_num"] = kept["month"].dt.month
        kept["month_sin"] = np.sin(2.0 * np.pi * kept["month_num"] / 12.0)
        kept["month_cos"] = np.cos(2.0 * np.pi * kept["month_num"] / 12.0)
        frames.append(kept)

    ext = pd.concat(frames, ignore_index=True)
    # Keep only months complete across ALL 38 districts
    month_counts = ext.groupby("month")["district_id"].nunique()
    common_months = sorted(month_counts[month_counts == len(districts)].index.tolist())
    ext = ext[ext["month"].isin(common_months)].copy()
    included_labels = [pd.Timestamp(m).strftime("%Y-%m") for m in common_months]
    return ext, included_labels, sorted(excluded_months)


def main() -> int:
    districts = pd.read_csv(DISTRICTS_CSV)
    master_base = pd.read_parquet(PROCESSED_DIR / "master_district_month.parquet")
    master_base["month"] = pd.to_datetime(master_base["month"])

    ext_2026, included_months, excluded_months = aggregate_complete_2026_months(districts)
    print(f"2026 complete months (>=90% valid days, all 38 districts): {included_months}")
    print(f"2026 excluded incomplete months: {excluded_months}")

    combined = pd.concat([master_base, ext_2026[master_base.columns]], ignore_index=True)
    combined = combined.sort_values(["district_id", "month"]).reset_index(drop=True)
    assert combined.duplicated(subset=["district_id", "month"]).sum() == 0

    # Load PRE-FITTED training-only climatology & SPI parameters (NO refitting!)
    clim_nested = json.loads((MODELS_DIR / "rainfall_climatology.json").read_text(encoding="utf-8"))["values"]
    spi_params = json.loads((MODELS_DIR / "spi_params.json").read_text(encoding="utf-8"))["params"]

    m1_ext = build_rainfall_features(combined)
    m1_ext_path = PROCESSED_DIR / "m1_rainfall_extended.parquet"
    m1_ext.to_parquet(m1_ext_path, index=False)

    m2_ext = build_drought_features(combined, clim_nested, spi_params)
    m2_ext_path = PROCESSED_DIR / "m2_drought_extended.parquet"
    m2_ext.to_parquet(m2_ext_path, index=False)

    print(f"Saved {m1_ext_path} ({len(m1_ext):,} rows, max_month={m1_ext['month'].max():%Y-%m})")
    print(f"Saved {m2_ext_path} ({len(m2_ext):,} rows, max_month={m2_ext['month'].max():%Y-%m})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
