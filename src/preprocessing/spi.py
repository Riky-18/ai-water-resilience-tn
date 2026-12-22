"""Standardized Precipitation Index (SPI) using training-only gamma fitting.

Follows WMO/GWP mixed-gamma formulation:
  H(x) = q + (1 - q) * G(x)
where q = P(X == 0) in the calibration period and G(x) is the gamma CDF fitted
on strictly positive calibration values for each (district_id, calendar_month).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gamma, norm

EPS = 1e-6


def fit_spi_params(
    df: pd.DataFrame,
    scale: int,
    train_end_year: int = 2014,
    rain_col: str = "rain_mm",
    group_col: str = "district_id",
    date_col: str = "month",
) -> dict[str, dict[str, dict[str, float]]]:
    """Fit gamma distribution parameters on training years only."""
    ordered = df.sort_values([group_col, date_col]).copy()
    ordered["roll_sum"] = (
        ordered.groupby(group_col)[rain_col]
        .rolling(window=scale, min_periods=scale)
        .sum()
        .reset_index(level=0, drop=True)
    )
    ordered["cal_month"] = pd.to_datetime(ordered[date_col]).dt.month
    ordered["year"] = pd.to_datetime(ordered[date_col]).dt.year

    train = ordered[ordered["year"] <= train_end_year].dropna(subset=["roll_sum"])
    params: dict[str, dict[str, dict[str, float]]] = {}

    for (district_id, cal_month), grp in train.groupby([group_col, "cal_month"]):
        vals = grp["roll_sum"].to_numpy(dtype=float)
        n_total = len(vals)
        zeros = vals <= 0.0
        q = float(zeros.sum() / n_total) if n_total > 0 else 0.0
        pos = vals[~zeros]

        if len(pos) >= 3 and np.std(pos) > 0:
            shape, _, scale_param = gamma.fit(pos, floc=0.0)
            entry = {
                "q": q,
                "shape": float(shape),
                "scale": float(scale_param),
                "n_train": int(n_total),
                "n_pos": int(len(pos)),
                "degenerate": False,
            }
        else:
            # Extremely dry or insufficient positive observations
            entry = {
                "q": q,
                "shape": 1.0,
                "scale": float(np.mean(pos)) if len(pos) > 0 else 1.0,
                "n_train": int(n_total),
                "n_pos": int(len(pos)),
                "degenerate": True,
            }

        params.setdefault(str(district_id), {})[str(int(cal_month))] = entry

    return params


def transform_spi(
    df: pd.DataFrame,
    params: dict[str, dict[str, dict[str, float]]],
    scale: int,
    rain_col: str = "rain_mm",
    group_col: str = "district_id",
    date_col: str = "month",
) -> pd.Series:
    """Apply pre-fitted SPI gamma parameters without refitting."""
    ordered = df.sort_values([group_col, date_col]).copy()
    roll_sum = (
        ordered.groupby(group_col)[rain_col]
        .rolling(window=scale, min_periods=scale)
        .sum()
        .reset_index(level=0, drop=True)
    )
    cal_month = pd.to_datetime(ordered[date_col]).dt.month

    spi_vals = np.full(len(ordered), np.nan, dtype=float)
    for i, (district_id, m, x) in enumerate(
        zip(ordered[group_col].astype(str), cal_month.astype(int), roll_sum.to_numpy(dtype=float))
    ):
        if np.isnan(x):
            continue
        p = params.get(district_id, {}).get(str(m))
        if p is None:
            continue
        q = p["q"]
        if x <= 0.0:
            prob = q
        else:
            cdf = gamma.cdf(x, a=p["shape"], loc=0.0, scale=p["scale"])
            prob = q + (1.0 - q) * float(cdf)
        prob = float(np.clip(prob, EPS, 1.0 - EPS))
        spi_vals[i] = float(norm.ppf(prob))

    return pd.Series(spi_vals, index=ordered.index, name=f"spi_{scale}").reindex(df.index)


def classify_spi3(spi3: pd.Series) -> pd.Series:
    """Classify SPI-3 into Low / Medium / High (Section 3.2 design choice)."""
    out = pd.Series(pd.NA, index=spi3.index, dtype="object")
    valid = spi3.notna()
    vals = spi3[valid]
    out.loc[valid & (vals > -1.0)] = "Low"
    out.loc[valid & (vals <= -1.0) & (vals > -1.5)] = "Medium"
    out.loc[valid & (vals <= -1.5)] = "High"
    return out
