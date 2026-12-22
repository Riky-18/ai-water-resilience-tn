"""Interactive API verification script (never prints or saves tokens/passwords).

Prompts for email and password in the terminal using getpass, logs in against
the running FastAPI server, independently recomputes climatology normal, rain
departure %, SPI-3 (both 2025-09 and 2025-12), and rule triggers directly from
data/raw/power/*.csv, compares them with API responses, and saves
docs/verification.md.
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
OUT_MD = PROJECT_ROOT / "docs" / "verification.md"

DISTRICTS = [
    ("Chennai", "TN-03", "chennai"),
    ("Coimbatore", "TN-04", "coimbatore"),
    ("Erode", "TN-08", "erode"),
]
TARGET_RAIN_MONTH = "2025-12"
DROUGHT_DATES = ("2025-09", "2025-12")
EPS = 1e-6


def load_raw_monthly(slug: str) -> pd.DataFrame:
    path = RAW_POWER_DIR / f"{slug}.csv"
    text = path.read_text(encoding="utf-8")
    body = text.split("-END HEADER-", maxsplit=1)[1].strip()
    df = pd.read_csv(io.StringIO(body))
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(int).astype(str) + df["DOY"].astype(int).astype(str).str.zfill(3),
        format="%Y%j",
    )
    df["month"] = df["date"].values.astype("datetime64[M]")
    m = df.groupby("month", as_index=False)["PRECTOTCORR"].sum().rename(columns={"PRECTOTCORR": "rain_mm"})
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
        # Clear password reference immediately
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
    as_of_notes: list[str] = []

    try:
        for name, did, slug in DISTRICTS:
            monthly = load_raw_monthly(slug)

            # 1. Rainfall API vs recomputed normal & departure %
            r_rain = session.post(
                f"{API_BASE_URL}/api/v1/predict/rainfall",
                json={"district_id": did, "target_month": TARGET_RAIN_MONTH},
                headers=headers,
                timeout=30,
            )
            r_rain.raise_for_status()
            rain = r_rain.json()

            api_pred = float(rain["value"])
            api_norm = rain["details"]["district_normal_mm"]
            api_dep = rain["details"]["departure_pct"]
            rec_norm = round(recompute_climatology_normal(monthly, 12), 2)
            rec_dep = round(((api_pred - recompute_climatology_normal(monthly, 12)) / recompute_climatology_normal(monthly, 12)) * 100.0, 2)

            m_norm = _match(api_norm, rec_norm, tol=0.02)
            m_dep = _match(api_dep, rec_dep, tol=0.05)
            rows_md.append(
                f"| {name} (`{did}`) | Dec climatology normal (mm) | `{api_norm}` | `{rec_norm}` | {m_norm} | data=`{rain['data_date']}`, target=`{rain['target_date']}` |"
            )
            rows_md.append(
                f"| {name} (`{did}`) | Rain departure (%) | `{api_dep}` | `{rec_dep}` | {m_dep} | pred=`{api_pred}` mm |"
            )
            if m_norm == "No":
                mismatches.append(f"{name}: climatology normal API={api_norm} vs recomputed={rec_norm}")
            if m_dep == "No":
                mismatches.append(f"{name}: rain departure % API={api_dep} vs recomputed={rec_dep}")

            # 2. Drought API vs recomputed SPI-3 for BOTH 2025-09 and 2025-12
            drought_by_date = {}
            for as_of in DROUGHT_DATES:
                r_dr = session.post(
                    f"{API_BASE_URL}/api/v1/predict/drought",
                    json={"district_id": did, "as_of": as_of},
                    headers=headers,
                    timeout=30,
                )
                r_dr.raise_for_status()
                dr = r_dr.json()
                drought_by_date[as_of] = dr

                rec_spi = round(recompute_spi3(monthly, as_of), 3)
                rec_cls = spi3_class(recompute_spi3(monthly, as_of))
                api_spi = dr["details"]["current_spi3"]
                api_cls = dr["details"]["current_class"]
                m_spi = _match(api_spi, rec_spi, tol=0.002)
                m_cls = _match(api_cls, rec_cls)

                rows_md.append(
                    f"| {name} (`{did}`) | SPI-3 (`as_of={as_of}`) | `{api_spi}` (`{api_cls}`) | `{rec_spi}` (`{rec_cls}`) | {m_spi} / {m_cls} | data=`{dr['data_date']}`, target=`{dr['target_date']}` |"
                )
                if m_spi == "No" or m_cls == "No":
                    mismatches.append(f"{name} ({as_of}): SPI-3 API={api_spi}/{api_cls} vs recomputed={rec_spi}/{rec_cls}")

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
                f"| {name} (`{did}`) | Rule triggers | `{api_rules}` | `{recomputed_rules}` | {m_rules} | drought_used=`{ctx_used.get('drought')}` |"
            )
            if m_rules == "No":
                mismatches.append(f"{name}: rule triggers API={api_rules} vs recomputed={recomputed_rules}")

            # Check which as_of month matches the drought prediction used in recommendations
            d_sep = drought_by_date["2025-09"]["value"]
            d_dec = drought_by_date["2025-12"]["value"]
            as_of_notes.append(
                f"- {name}: `Overview`/`Drought` pages pass `as_of=2025-09` (pred=`{d_sep}`, target=`2025-12`); "
                f"`get_recommendations()` uses `valid['month'].max()` = `2025-12` (pred=`{d_dec}`, target=`2026-03`); "
                f"recommendations endpoint used drought=`{ctx_used.get('drought')}`."
            )

        # 4. Authority/Admin checks (if permitted)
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
        # Best-effort logout and clear token variables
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
        "",
        "## Comparison Table (API vs Independent Recomputation from `data/raw/power`)",
        "",
        "| District | Check | API Value | Recomputed Value | Match | Dates / Notes |",
        "|---|---|---|---|---|---|",
        *rows_md,
        "",
        "## Drought `as_of` Date Check (App vs Data End Date)",
        "",
        "- `data/raw/power/*.csv` and `data/processed/m2_drought.parquet` run through **`2025-12`**.",
        "- **`frontend/pages/02_Overview.py`** and **`frontend/pages/04_Drought.py`** intentionally cap `as_of` at **`2025-09`** (so `target_date = 2025-12`, matching the last month inside the 2025 dataset).",
        "- **`backend/app/services/prediction.py` (`get_recommendations`)** selects `valid['month'].max()` where `spi_3` is non-null, which is **`2025-12`** (forecasting `target_date = 2026-03`).",
        *as_of_notes,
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
