"""Aggregate NASA POWER daily CSVs to monthly district datasets and build features.

Outputs:
  data/processed/master_district_month.parquet
  data/processed/m1_rainfall.parquet
  data/processed/m2_drought.parquet
  models/spi_params.json
  models/rainfall_climatology.json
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

from src.preprocessing.spi import classify_spi3, fit_spi_params, transform_spi

DISTRICTS_CSV = PROJECT_ROOT / "data" / "external" / "districts.csv"
RAW_POWER_DIR = PROJECT_ROOT / "data" / "raw" / "power"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

POWER_PARAMS = ["PRECTOTCORR", "T2M", "RH2M", "PS", "WS10M"]
MISSING_SENTINEL = -999.0
MIN_VALID_DAY_FRACTION = 0.90  # Section 5.2 design choice
TRAIN_END_YEAR = 2014
SPI_SCALES = (1, 3, 6, 12)


def slugify(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def load_daily_power_csv(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8")
    marker = "-END HEADER-"
    if marker not in text:
        raise ValueError(f"{path.name}: missing {marker}")
    body = text.split(marker, maxsplit=1)[1].strip()
    df = pd.read_csv(io.StringIO(body))
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(int).astype(str) + df["DOY"].astype(int).astype(str).str.zfill(3),
        format="%Y%j",
    )
    for col in POWER_PARAMS:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace(MISSING_SENTINEL, np.nan)
    return df


def aggregate_monthly(districts: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for _, d in districts.iterrows():
        csv_path = RAW_POWER_DIR / f"{slugify(d['name'])}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing raw file: {csv_path}")
        daily = load_daily_power_csv(csv_path)
        daily["month"] = daily["date"].values.astype("datetime64[M]")
        daily["days_in_month"] = daily["date"].dt.days_in_month

        monthly = (
            daily.groupby("month", as_index=False)
            .agg(
                rain_mm=("PRECTOTCORR", "sum"),
                rain_valid_days=("PRECTOTCORR", "count"),
                days_in_month=("days_in_month", "first"),
                T2M_mean=("T2M", "mean"),
                RH2M_mean=("RH2M", "mean"),
                PS_mean=("PS", "mean"),
                WS10M_mean=("WS10M", "mean"),
            )
        )
        # Section 5.2: require >= 90% valid days for monthly rainfall sum
        insufficient = (monthly["rain_valid_days"] / monthly["days_in_month"]) < MIN_VALID_DAY_FRACTION
        monthly.loc[insufficient, "rain_mm"] = np.nan
        monthly["district_id"] = d["district_id"]
        monthly["district_name"] = d["name"]
        monthly["latitude"] = float(d["latitude"])
        monthly["longitude"] = float(d["longitude"])
        frames.append(monthly)

    master = pd.concat(frames, ignore_index=True)
    master = master.sort_values(["district_id", "month"]).reset_index(drop=True)
    master["month_num"] = master["month"].dt.month
    master["month_sin"] = np.sin(2.0 * np.pi * master["month_num"] / 12.0)
    master["month_cos"] = np.cos(2.0 * np.pi * master["month_num"] / 12.0)
    return master


def build_rainfall_features(master: pd.DataFrame) -> pd.DataFrame:
    """Build Module 1 dataset: features at time t, target rain_mm at time t+1."""
    df = master.sort_values(["district_id", "month"]).copy()
    grp = df.groupby("district_id")

    for lag in (1, 2, 3, 12):
        df[f"rain_lag_{lag}"] = grp["rain_mm"].shift(lag)

    # Section 7.3: shift(1) before every rolling window
    shifted_rain = grp["rain_mm"].shift(1)
    df["rain_roll_3"] = (
        shifted_rain.groupby(df["district_id"])
        .rolling(window=3, min_periods=3)
        .sum()
        .reset_index(level=0, drop=True)
    )
    df["rain_roll_6"] = (
        shifted_rain.groupby(df["district_id"])
        .rolling(window=6, min_periods=6)
        .sum()
        .reset_index(level=0, drop=True)
    )

    df["target_month"] = grp["month"].shift(-1)
    df["target_rain_mm"] = grp["rain_mm"].shift(-1)
    df["target_month_num"] = df["target_month"].dt.month
    return df


def compute_training_climatology(master: pd.DataFrame, train_end_year: int = TRAIN_END_YEAR) -> dict:
    train = master[master["month"].dt.year <= train_end_year]
    clim = (
        train.groupby(["district_id", "month_num"], as_index=False)["rain_mm"]
        .mean()
        .rename(columns={"rain_mm": "rain_clim_mm"})
    )
    nested: dict[str, dict[str, float]] = {}
    for _, r in clim.iterrows():
        nested.setdefault(str(r["district_id"]), {})[str(int(r["month_num"]))] = float(r["rain_clim_mm"])
    return nested


def build_drought_features(
    master: pd.DataFrame,
    clim_nested: dict,
    spi_params_by_scale: dict[str, dict],
) -> pd.DataFrame:
    """Build Module 2 dataset: features at time t, target SPI-3 class at time t+3."""
    df = master.sort_values(["district_id", "month"]).copy()
    for k in SPI_SCALES:
        df[f"spi_{k}"] = transform_spi(df, spi_params_by_scale[str(k)], scale=k)

    df["rain_clim_mm"] = [
        clim_nested.get(str(d), {}).get(str(int(m)), np.nan)
        for d, m in zip(df["district_id"], df["month_num"])
    ]
    df["rain_anom_mm"] = df["rain_mm"] - df["rain_clim_mm"]
    df["spi3_class"] = classify_spi3(df["spi_3"])

    grp = df.groupby("district_id")
    df["target_month"] = grp["month"].shift(-3)
    df["target_spi3"] = grp["spi_3"].shift(-3)
    df["target_spi3_class"] = grp["spi3_class"].shift(-3)
    return df


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    districts = pd.read_csv(DISTRICTS_CSV)
    print(f"Aggregating daily NASA POWER data for {len(districts)} districts...")
    master = aggregate_monthly(districts)
    assert master.duplicated(subset=["district_id", "month"]).sum() == 0, "Duplicate (district_id, month)!"

    master_path = PROCESSED_DIR / "master_district_month.parquet"
    master.to_parquet(master_path, index=False)
    print(f"Saved {master_path} ({len(master):,} rows, {master['month'].min():%Y-%m}..{master['month'].max():%Y-%m})")

    # Fit climatology on training years only (1981-2014)
    clim_nested = compute_training_climatology(master, train_end_year=TRAIN_END_YEAR)
    clim_path = MODELS_DIR / "rainfall_climatology.json"
    clim_path.write_text(
        json.dumps(
            {
                "train_end_year": TRAIN_END_YEAR,
                "metric": "mean monthly rain_mm per (district_id, calendar_month)",
                "values": clim_nested,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {clim_path}")

    # Module 1: Rainfall
    m1 = build_rainfall_features(master)
    m1_path = PROCESSED_DIR / "m1_rainfall.parquet"
    m1.to_parquet(m1_path, index=False)
    print(f"Saved {m1_path} ({len(m1):,} rows)")

    # Fit SPI gamma parameters on training years only (1981-2014)
    spi_params_by_scale = {}
    degenerate_count = 0
    for k in SPI_SCALES:
        params_k = fit_spi_params(master, scale=k, train_end_year=TRAIN_END_YEAR)
        spi_params_by_scale[str(k)] = params_k
        for d_map in params_k.values():
            for p in d_map.values():
                if p["degenerate"]:
                    degenerate_count += 1

    spi_params_path = MODELS_DIR / "spi_params.json"
    spi_params_path.write_text(
        json.dumps(
            {
                "train_end_year": TRAIN_END_YEAR,
                "scales": list(SPI_SCALES),
                "degenerate_groups": degenerate_count,
                "params": spi_params_by_scale,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {spi_params_path} (degenerate district-month groups: {degenerate_count})")

    # Module 2: Drought
    m2 = build_drought_features(master, clim_nested, spi_params_by_scale)
    m2_path = PROCESSED_DIR / "m2_drought.parquet"
    m2.to_parquet(m2_path, index=False)
    print(f"Saved {m2_path} ({len(m2):,} rows)")
    print("\nSPI-3 class distribution (non-null):")
    print(m2["spi3_class"].value_counts(dropna=True).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
