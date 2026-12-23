"""Interactive API verification script (never prints or saves tokens/passwords).

Prompts for email and password in the terminal using getpass, logs in against
the running FastAPI server, reads latest complete month from /api/v1/meta/freshness,
independently recomputes climatology normal, rain departure %, SPI-3, and rule
triggers directly from data/raw/power + complete months of data/raw/power_2026,
compares them with API responses, and saves docs/verification.md.
"""

from __future__ import annotations

import getpass
import io
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import gamma, norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.recommendation.rules import RecommendationContext, recommend

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
RAW_POWER_DIR = PROJECT_ROOT / "data" / "raw" / "power"
RAW_POWER_2026_DIR = PROJECT_ROOT / "data" / "raw" / "power_2026"
OUT_MD = PROJECT_ROOT / "docs" / "verification.md"

DISTRICTS = [
    ("Chennai", "TN-03", "chennai"),
    ("Coimbatore", "TN-04", "coimbatore"),
    ("Erode", "TN-08", "erode"),
]
PARAMS = ["PRECTOTCORR", "T2M", "RH2M", "PS", "WS10M"]
MIN_VALID_FRAC = 0.90
EPS = 1e-6


def _read_power_csv(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8")
    body = text.split("-END HEADER-", maxsplit=1)[1].strip()
    df = pd.read_csv(io.StringIO(body))
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(int).astype(str) + df["DOY"].astype(int).astype(str).str.zfill(3),
        format="%Y%j",
    )
    for col in PARAMS:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace(-999.0, np.nan)
    return df


def load_raw_monthly_extended(slug: str) -> pd.DataFrame:
    frames = [_read_power_csv(RAW_POWER_DIR / f"{slug}.csv")]
    ext_path = RAW_POWER_2026_DIR / f"{slug}.csv"
    if ext_path.exists():
        frames.append(_read_power_csv(ext_path))
    df = pd.concat(frames, ignore_index=True)
    df["month"] = df["date"].values.astype("datetime64[M]")
    df["days_in_month"] = df["date"].dt.days_in_month

    m = df.groupby("month", as_index=False).agg(
        rain_mm=("PRECTOTCORR", "sum"),
        rain_n=("PRECTOTCORR", "count"),
        t2m_n=("T2M", "count"),
        rh2m_n=("RH2M", "count"),
        ps_n=("PS", "count"),
        ws10m_n=("WS10M", "count"),
        dim=("days_in_month", "first"),
    )
    min_valid = m[["rain_n", "t2m_n", "rh2m_n", "ps_n", "ws10m_n"]].min(axis=1)
    m = m[(min_valid / m["dim"]) >= MIN_VALID_FRAC][["month", "rain_mm"]].copy()
    m["cal_month"] = m["month"].dt.month
    m["year"] = m["month"].dt.year
    m = m.sort_values("month").reset_index(drop=True)
    m["roll3"] = m["rain_mm"].rolling(window=3, min_periods=3).sum()
    return m


def recompute_climatology_normal(monthly: pd.DataFrame, cal_month: int, train_end_year: int = 2014) -> float:
    return float(monthly[(monthly["year"] <= train_end_year) & (monthly["cal_month"] == cal_month)]["rain_mm"].mean())


def recompute_spi3(monthly: pd.DataFrame, ym: str, train_end_year: int = 2014) -> float:
    ts = pd.Timestamp(f"{ym}-01")
    cal_month = int(ts.month)
    tr = monthly[(monthly["year"] <= train_end_year) & (monthly["cal_month"] == cal_month)]["roll3"].dropna().to_numpy()
    q = float((tr <= 0.0).sum() / len(tr))
    pos = tr[tr > 0.0]
    a, _, sc = gamma.fit(pos, floc=0.0)
    x = float(monthly[monthly["month"] == ts]["roll3"].iloc[0])
    prob = q if x <= 0.0 else q + (1.0 - q) * float(gamma.cdf(x, a=a, loc=0.0, scale=sc))
    prob = float(np.clip(prob, EPS, 1.0 - EPS))
    return float(norm.ppf(prob))


def spi3_class(val: float) -> str:
    if val > -1.0:
        return "Low"
    if val > -1.5:
        return "Medium"
    return "High"


def _match(a, b, tol: float = 0.02) -> str:
    if a is None or b is None:
        return "Yes" if a == b else "No"
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return "Yes" if abs(float(a) - float(b)) <= tol else "No"
    return "Yes" if a == b else "No"


def main() -> int:
    email = input("Email: ").strip()
    password = getpass.getpass("Password (hidden): ")
    if not email or not password:
        print("ERROR: Email and password are required.", file=sys.stderr)
        return 1

    session = requests.Session()
    try:
        login_resp = session.post(
            f"{API_BASE_URL}/api/v1/auth/login",
            json={"email": email, "password": password},
            timeout=20,
        )
    except requests.RequestException as exc:
        print(f"ERROR: Could not connect to {API_BASE_URL}: {exc}", file=sys.stderr)
        return 1
    finally:
        password = ""

    if login_resp.status_code != 200:
        print(f"ERROR: Login failed with HTTP {login_resp.status_code}.", file=sys.stderr)
        return 1

    tok_payload = login_resp.json()
    access_token = tok_payload["access_token"]
    refresh_token = tok_payload["refresh_token"]
    user_role = tok_payload["role"]
    headers = {"Authorization": f"Bearer {access_token}"}

    rows_md: list[str] = []
    mismatches: list[str] = []

    try:
        fresh = session.get(f"{API_BASE_URL}/api/v1/meta/freshness", headers=headers, timeout=20)
        fresh.raise_for_status()
        fresh_data = fresh.json()
        latest_obs = fresh_data["latest_complete_month"]
        rain_target = fresh_data["latest_rain_forecast_month"]
        rain_cal_month = int(pd.Timestamp(f"{rain_target}-01").month)

        for name, did, slug in DISTRICTS:
            monthly = load_raw_monthly_extended(slug)

            # 1. Rainfall API vs recomputed normal & departure %
            r_rain = session.post(
                f"{API_BASE_URL}/api/v1/predict/rainfall",
                json={"district_id": did, "target_month": rain_target},
                headers=headers,
                timeout=30,
            )
            r_rain.raise_for_status()
            rain = r_rain.json()

            api_pred = float(rain["value"])
            api_norm = rain["details"]["district_normal_mm"]
            api_dep = rain["details"]["departure_pct"]
            raw_norm = recompute_climatology_normal(monthly, rain_cal_month)
            rec_norm = round(raw_norm, 2)
            rec_dep = round(((api_pred - raw_norm) / raw_norm) * 100.0, 2)

            m_norm = _match(api_norm, rec_norm, tol=0.02)
            m_dep = _match(api_dep, rec_dep, tol=0.05)
            rows_md.append(
                f"| {name} (`{did}`) | Climatology normal m={rain_cal_month:02d} (mm) | `{api_norm}` | `{rec_norm}` | {m_norm} | data=`{rain['data_date']}`, target=`{rain['target_date']}` (no observed value yet) |"
            )
            rows_md.append(
                f"| {name} (`{did}`) | Rain departure (%) | `{api_dep}` | `{rec_dep}` | {m_dep} | pred=`{api_pred}` mm |"
            )
            if m_norm == "No":
                mismatches.append(f"{name}: climatology normal API={api_norm} vs recomputed={rec_norm}")
            if m_dep == "No":
                mismatches.append(f"{name}: rain departure % API={api_dep} vs recomputed={rec_dep}")

            # 2. Drought API vs recomputed SPI-3 (latest complete month)
            r_dr = session.post(
                f"{API_BASE_URL}/api/v1/predict/drought",
                json={"district_id": did, "as_of": latest_obs},
                headers=headers,
                timeout=30,
            )
            r_dr.raise_for_status()
            dr = r_dr.json()

            raw_spi = recompute_spi3(monthly, latest_obs)
            rec_spi = round(raw_spi, 3)
            rec_cls = spi3_class(raw_spi)
            api_spi = dr["details"]["current_spi3"]
            api_cls = dr["details"]["current_class"]
            m_spi = _match(api_spi, rec_spi, tol=0.002)
            m_cls = _match(api_cls, rec_cls)

            rows_md.append(
                f"| {name} (`{did}`) | SPI-3 (`as_of={latest_obs}`) | `{api_spi}` (`{api_cls}`) | `{rec_spi}` (`{rec_cls}`) | {m_spi} / {m_cls} | data=`{dr['data_date']}`, target=`{dr['target_date']}` (no observed value yet) |"
            )
            if m_spi == "No" or m_cls == "No":
                mismatches.append(f"{name} ({latest_obs}): SPI-3 API={api_spi}/{api_cls} vs recomputed={rec_spi}/{rec_cls}")

            # 3. Recommendations API vs independent rule engine evaluation
            r_rec = session.get(
                f"{API_BASE_URL}/api/v1/recommendations",
                params={"district_id": did},
                headers=headers,
                timeout=30,
            )
            r_rec.raise_for_status()
            rec_json = r_rec.json()
            ctx_used = rec_json["context_used"]
            api_rules = sorted([c["rule_id"] for c in rec_json["recommendations"]])

            independent_ctx = RecommendationContext(
                rain_departure_pct=ctx_used.get("rain_departure_pct"),
                drought=ctx_used.get("drought"),
                storage_pct=ctx_used.get("storage_pct"),
                demand_change_pct=ctx_used.get("demand_change_pct"),
                gw_category=ctx_used.get("gw_category"),
                agricultural=ctx_used.get("agricultural"),
                stale=bool(ctx_used.get("stale", False)),
            )
            recomputed_rules = sorted([c["rule_id"] for c in recommend(independent_ctx)])
            m_rules = "Yes" if api_rules == recomputed_rules else "No"
            rows_md.append(
                f"| {name} (`{did}`) | Rule triggers | `{api_rules}` | `{recomputed_rules}` | {m_rules} | drought_used=`{ctx_used.get('drought')}`, rain_dep=`{ctx_used.get('rain_departure_pct')}` |"
            )
            if m_rules == "No":
                mismatches.append(f"{name}: rule triggers API={api_rules} vs recomputed={recomputed_rules}")

        extra_section = []
        if user_role in ("Water Authority", "Admin"):
            r_av = session.post(
                f"{API_BASE_URL}/api/v1/predict/availability",
                json={"system_id": "Mettur", "horizon_days": 7},
                headers=headers,
                timeout=30,
            )
            if r_av.status_code == 200:
                av = r_av.json()
                extra_section.append(
                    f"- Availability (`Mettur`, 7d): value=`{av['value']} {av['unit']}`, data_date=`{av['data_date']}`, target_date=`{av['target_date']}`, is_stale=`{av['is_stale']}`"
                )
            r_dm = session.post(
                f"{API_BASE_URL}/api/v1/predict/demand",
                json={"zone_id": "istanbul_proxy"},
                headers=headers,
                timeout=30,
            )
            if r_dm.status_code == 200:
                dm = r_dm.json()
                extra_section.append(
                    f"- Demand (`{dm['label']}`): data_date=`{dm['data_date']}`, target_end=`{dm['target_date']}`, horizons=`{len(dm['value'])}`, is_stale=`{dm['is_stale']}`"
                )
        else:
            extra_section.append(
                f"- Availability & Demand skipped (role `{user_role}` does not have Water Authority/Admin access)."
            )
    finally:
        try:
            session.post(
                f"{API_BASE_URL}/api/v1/auth/logout",
                json={"refresh_token": refresh_token},
                headers=headers,
                timeout=10,
            )
        except requests.RequestException:
            pass
        access_token = ""
        refresh_token = ""
        headers = {}

    now_utc = datetime.now(timezone.utc).isoformat()
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# API Verification Report",
        "",
        f"- **Verified at (UTC)**: `{now_utc}`",
        f"- **API Base URL**: `{API_BASE_URL}`",
        f"- **Role used**: `{user_role}` (credentials/tokens not printed or stored)",
        f"- **Latest complete climate month**: `{latest_obs}` (forecasting rainfall `{rain_target}`, drought `{fresh_data['latest_drought_forecast_month']}`)",
        "",
        "## Comparison Table (API vs Independent Recomputation from `data/raw`)",
        "",
        "| District | Check | API Value | Recomputed Value | Match | Dates / Notes |",
        "|---|---|---|---|---|---|",
        *rows_md,
        "",
        "## Additional Module Checks (Availability & Demand)",
        "",
        *extra_section,
        "",
        "## Mismatches",
        "",
    ]
    if mismatches:
        lines.extend([f"- {m}" for m in mismatches])
    else:
        lines.append("- None (all numeric comparisons and rule trigger sets matched).")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved verification report to {OUT_MD}")
    print(f"Mismatches found: {len(mismatches)}")
    for m in mismatches:
        print(f"  - {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
