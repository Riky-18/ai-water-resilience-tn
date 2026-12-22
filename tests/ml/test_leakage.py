"""Leakage tests for rainfall and drought feature pipelines (Sections 7.3 & 13)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.features import build_rainfall_features
from src.preprocessing.spi import fit_spi_params, transform_spi


def _make_district_df(rain_values: list[float]) -> pd.DataFrame:
    months = pd.date_range("1981-01-01", periods=len(rain_values), freq="MS")
    return pd.DataFrame(
        {
            "district_id": "TN-01",
            "district_name": "Ariyalur",
            "month": months,
            "month_num": months.month,
            "month_sin": np.sin(2.0 * np.pi * months.month / 12.0),
            "month_cos": np.cos(2.0 * np.pi * months.month / 12.0),
            "rain_mm": rain_values,
            "T2M_mean": 28.0,
            "RH2M_mean": 70.0,
            "PS_mean": 100.5,
            "WS10M_mean": 3.0,
            "latitude": 11.139,
            "longitude": 79.0737,
        }
    )


def test_rainfall_lags_and_rolling_use_only_past():
    """Changing future rainfall must leave past lag and rolling features unchanged."""
    base = _make_district_df([float(i * 10) for i in range(1, 25)])
    perturbed = base.copy()
    cutoff = 15
    perturbed.loc[cutoff:, "rain_mm"] = 9999.0

    f_base = build_rainfall_features(base)
    f_pert = build_rainfall_features(perturbed)

    check_cols = ["rain_lag_1", "rain_lag_2", "rain_lag_3", "rain_lag_12", "rain_roll_3", "rain_roll_6"]
    pd.testing.assert_frame_equal(
        f_base.loc[:cutoff - 1, check_cols],
        f_pert.loc[:cutoff - 1, check_cols],
    )
    # Also verify exact shift(1) rolling definition on a simple slice
    assert f_base.loc[3, "rain_roll_3"] == 10.0 + 20.0 + 30.0
    assert f_base.loc[3, "rain_lag_1"] == 30.0


def test_spi_gamma_fit_ignores_post_2014_data():
    """Perturbing post-2014 rainfall must not change fitted SPI gamma parameters or pre-2015 SPI."""
    rng = np.random.default_rng(0)
    n_months = 45 * 12  # 1981-2025
    rain = rng.gamma(shape=2.0, scale=40.0, size=n_months).tolist()
    base = _make_district_df(rain)
    perturbed = base.copy()
    perturbed.loc[perturbed["month"] >= "2015-01-01", "rain_mm"] = 5000.0

    params_base = fit_spi_params(base, scale=3, train_end_year=2014)
    params_pert = fit_spi_params(perturbed, scale=3, train_end_year=2014)
    assert params_base == params_pert

    spi_base = transform_spi(base, params_base, scale=3)
    spi_pert = transform_spi(perturbed, params_pert, scale=3)
    mask_pre_2015 = base["month"] < "2015-01-01"
    pd.testing.assert_series_equal(spi_base[mask_pre_2015], spi_pert[mask_pre_2015])


def test_drought_split_has_three_month_gap():
    """Verify the actual processed drought dataset respects the 3-month gap boundary."""
    df = pd.read_parquet("data/processed/m2_drought.parquet").dropna(subset=["target_month", "target_spi3_class"])
    df["month"] = pd.to_datetime(df["month"])
    df["target_month"] = pd.to_datetime(df["target_month"])

    train = df[df["target_month"] <= "2014-12-01"]
    val = df[(df["month"] >= "2015-01-01") & (df["target_month"] <= "2019-12-01")]
    test = df[(df["month"] >= "2020-01-01") & (df["target_month"] <= "2025-12-01")]

    assert (val["target_month"].min() - train["target_month"].max()).days >= 90
    assert (test["target_month"].min() - val["target_month"].max()).days >= 90
