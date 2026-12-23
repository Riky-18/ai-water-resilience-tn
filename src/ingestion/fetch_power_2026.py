"""Download NASA POWER 2026 daily data for all 38 Tamil Nadu districts.

Saves untouched raw CSVs into data/raw/power_2026/ (separate from 1981-2025).
Never fills missing values (-999). Records URL, timestamp, bytes, and SHA-256
in data/raw/power_2026/manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = ["PRECTOTCORR", "T2M", "RH2M", "PS", "WS10M"]
START_DATE = "20260101"
END_DATE = "20261223"
COMMUNITY = "AG"
MISSING_SENTINEL = -999.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DISTRICTS_CSV = PROJECT_ROOT / "data" / "external" / "districts.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "power_2026"


def slugify(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_url(lat: float, lon: float, start: str, end: str) -> str:
    return (
        f"{BASE_URL}?parameters={','.join(PARAMETERS)}"
        f"&community={COMMUNITY}"
        f"&latitude={lat}&longitude={lon}"
        f"&start={start}&end={end}"
        f"&format=CSV"
    )


def fetch_with_retry(
    session: requests.Session,
    url: str,
    max_retries: int = 4,
    timeout: int = 60,
    backoff_base: float = 2.0,
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200:
                if "-END HEADER-" not in resp.text:
                    raise ValueError(f"Missing -END HEADER- in response: {resp.text[:200]}")
                return resp
            retryable = resp.status_code in (429, 500, 502, 503, 504)
            err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            if not retryable:
                raise err
            last_error = err
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if isinstance(exc, RuntimeError) and str(exc).startswith("HTTP 4") and not str(exc).startswith("HTTP 429"):
                raise
        if attempt < max_retries:
            wait = backoff_base ** attempt
            print(f"    Attempt {attempt}/{max_retries} failed ({last_error}); retrying in {wait:.0f}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed after {max_retries} attempts: {last_error}")


def inspect_month_completeness(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    body = text.split("-END HEADER-", maxsplit=1)[1].strip()
    df = pd.read_csv(io.StringIO(body))
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(int).astype(str) + df["DOY"].astype(int).astype(str).str.zfill(3),
        format="%Y%j",
    )
    df["month"] = df["date"].dt.strftime("%Y-%m")
    df["days_in_month"] = df["date"].dt.days_in_month
    for col in PARAMETERS:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace(MISSING_SENTINEL, pd.NA)

    months = {}
    for ym, grp in df.groupby("month"):
        dim = int(grp["days_in_month"].iloc[0])
        valid_counts = {c: int(grp[c].notna().sum()) for c in PARAMETERS}
        min_frac = min(v / dim for v in valid_counts.values())
        months[ym] = {
            "days_in_month": dim,
            "valid_counts": valid_counts,
            "min_valid_fraction": round(min_frac, 4),
            "complete_ge_90pct": min_frac >= 0.90,
        }
    return {"rows": int(len(df)), "months": months}


def main() -> int:
    parser = argparse.ArgumentParser(description="Download NASA POWER 2026 daily CSVs.")
    parser.add_argument("--districts", type=Path, default=DEFAULT_DISTRICTS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.districts.open("r", encoding="utf-8", newline="") as f:
        districts = list(csv.DictReader(f))

    session = requests.Session()
    session.headers.update({"User-Agent": "water-resilience-mvp/1.0"})
    manifest_files = []

    print(f"Downloading 2026 data ({args.start}..{args.end}) for {len(districts)} districts into {args.output_dir}", flush=True)
    for idx, d in enumerate(districts, start=1):
        did = d["district_id"].strip()
        name = d["name"].strip()
        lat = float(d["latitude"])
        lon = float(d["longitude"])
        out_file = args.output_dir / f"{slugify(name)}.csv"
        url = build_url(lat, lon, args.start, args.end)

        if out_file.exists() and out_file.stat().st_size > 0:
            status = "skipped_existing"
            print(f"[{idx:02d}/{len(districts):02d}] SKIP {name}", flush=True)
        else:
            print(f"[{idx:02d}/{len(districts):02d}] FETCH {name} ({lat}, {lon})...", flush=True)
            resp = fetch_with_retry(session, url, max_retries=args.max_retries)
            tmp = out_file.with_suffix(".csv.tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(out_file)
            status = "downloaded"
            if args.sleep > 0 and idx < len(districts):
                time.sleep(args.sleep)

        info = inspect_month_completeness(out_file)
        complete_months = [m for m, v in sorted(info["months"].items()) if v["complete_ge_90pct"]]
        manifest_files.append(
            {
                "district_id": did,
                "name": name,
                "file": str(out_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "url": url,
                "bytes": out_file.stat().st_size,
                "sha256": sha256_file(out_file),
                "status": status,
                "rows": info["rows"],
                "complete_months": complete_months,
                "months": info["months"],
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        print(f"    -> rows={info['rows']} complete_months={complete_months}", flush=True)

    common_complete = sorted(set.intersection(*(set(f["complete_months"]) for f in manifest_files)))
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source": "NASA POWER Daily Point API (2026 extension)",
                "start_date": args.start,
                "end_date": args.end,
                "common_complete_months": common_complete,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "files": manifest_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nCommon complete months across all 38 districts (>=90% valid days): {common_complete}")
    print(f"Saved manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
