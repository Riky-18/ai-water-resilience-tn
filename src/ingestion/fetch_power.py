"""Download NASA POWER daily meteorology CSVs for Tamil Nadu districts.

Source API: https://power.larc.nasa.gov/api/temporal/daily/point
Parameters: PRECTOTCORR, T2M, RH2M, PS, WS10M
Period: 1981-01-01 to 2025-12-31
Community: AG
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
START_DATE = "19810101"
END_DATE = "20251231"
COMMUNITY = "AG"
MISSING_SENTINEL = -999.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DISTRICTS_CSV = PROJECT_ROOT / "data" / "external" / "districts.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "power"


def slugify(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_url(lat: float, lon: float) -> str:
    params_str = ",".join(PARAMETERS)
    return (
        f"{BASE_URL}?parameters={params_str}"
        f"&community={COMMUNITY}"
        f"&latitude={lat}&longitude={lon}"
        f"&start={START_DATE}&end={END_DATE}"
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
            response = session.get(url, timeout=timeout)
            if response.status_code == 200:
                if "-END HEADER-" not in response.text:
                    raise ValueError(
                        f"Unexpected response body (missing -END HEADER-): {response.text[:300]}"
                    )
                return response

            retryable = response.status_code in (429, 500, 502, 503, 504)
            msg = f"HTTP {response.status_code}: {response.text[:300]}"
            if not retryable:
                raise RuntimeError(msg)
            last_error = RuntimeError(msg)
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if isinstance(exc, RuntimeError) and str(exc).startswith("HTTP 4") and not str(exc).startswith("HTTP 429"):
                raise

        if attempt < max_retries:
            wait_s = backoff_base ** attempt
            print(
                f"    Attempt {attempt}/{max_retries} failed ({last_error}); retrying in {wait_s:.0f}s...",
                flush=True,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Failed after {max_retries} attempts for {url}: {last_error}")


def parse_power_csv(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8")
    marker = "-END HEADER-"
    if marker not in text:
        raise ValueError(f"{path.name}: missing {marker} marker")
    body = text.split(marker, maxsplit=1)[1].strip()
    df = pd.read_csv(io.StringIO(body))
    required_cols = {"YEAR", "DOY", *PARAMETERS}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"{path.name}: missing columns {sorted(missing_cols)}")
    df["DATE"] = pd.to_datetime(
        df["YEAR"].astype(int).astype(str) + df["DOY"].astype(int).astype(str).str.zfill(3),
        format="%Y%j",
    )
    return df


def inspect_file(path: Path) -> dict:
    df = parse_power_csv(path)
    expected_dates = pd.date_range(
        pd.to_datetime(START_DATE, format="%Y%m%d"),
        pd.to_datetime(END_DATE, format="%Y%m%d"),
        freq="D",
    )
    actual_dates = pd.DatetimeIndex(df["DATE"])
    missing_dates = int(len(expected_dates.difference(actual_dates)))
    duplicate_dates = int(actual_dates.duplicated().sum())

    missing_values = {}
    for col in PARAMETERS:
        numeric = pd.to_numeric(df[col], errors="coerce")
        count_sentinel = int((numeric == MISSING_SENTINEL).sum())
        count_nan = int(numeric.isna().sum())
        missing_values[col] = count_sentinel + count_nan

    return {
        "rows": int(len(df)),
        "min_date": df["DATE"].min().strftime("%Y-%m-%d"),
        "max_date": df["DATE"].max().strftime("%Y-%m-%d"),
        "missing_dates": missing_dates,
        "duplicate_dates": duplicate_dates,
        "missing_values": missing_values,
        "total_missing_values": int(sum(missing_values.values())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch NASA POWER daily data for Tamil Nadu districts.")
    parser.add_argument("--districts", type=Path, default=DEFAULT_DISTRICTS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to pause between downloads.")
    args = parser.parse_args()

    if not args.districts.exists():
        print(f"ERROR: districts file not found: {args.districts}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    summary_path = args.output_dir / "verification_summary.json"

    with args.districts.open("r", encoding="utf-8", newline="") as f:
        districts = list(csv.DictReader(f))

    print(f"Loaded {len(districts)} districts from {args.districts}", flush=True)
    print(f"Output directory: {args.output_dir}", flush=True)
    print(f"Parameters: {','.join(PARAMETERS)} | Range: {START_DATE} to {END_DATE}", flush=True)

    manifest_entries = []
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_map = {e["district_id"]: e for e in existing_manifest.get("files", [])}
        except json.JSONDecodeError:
            manifest_map = {}
    else:
        manifest_map = {}

    results = []
    session = requests.Session()
    session.headers.update({"User-Agent": "water-resilience-mvp/1.0"})

    for idx, row in enumerate(districts, start=1):
        district_id = row["district_id"].strip()
        name = row["name"].strip()
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        out_file = args.output_dir / f"{slugify(name)}.csv"
        url = build_url(lat, lon)

        if out_file.exists() and out_file.stat().st_size > 0:
            status = "skipped_existing"
            print(f"[{idx:02d}/{len(districts):02d}] SKIP {name} ({out_file.name} exists)", flush=True)
            retrieved_at = manifest_map.get(district_id, {}).get("retrieved_at")
        else:
            print(f"[{idx:02d}/{len(districts):02d}] FETCH {name} ({lat}, {lon})...", flush=True)
            try:
                response = fetch_with_retry(session, url, max_retries=args.max_retries)
            except Exception as exc:
                print(f"\nERROR downloading {name} ({district_id}): {exc}", file=sys.stderr, flush=True)
                print(f"URL: {url}", file=sys.stderr, flush=True)
                return 2

            tmp_file = out_file.with_suffix(".csv.tmp")
            tmp_file.write_bytes(response.content)
            tmp_file.replace(out_file)
            retrieved_at = datetime.now(timezone.utc).isoformat()
            status = "downloaded"
            if args.sleep > 0 and idx < len(districts):
                time.sleep(args.sleep)

        try:
            stats = inspect_file(out_file)
        except Exception as exc:
            print(f"\nERROR validating {out_file}: {exc}", file=sys.stderr, flush=True)
            return 3

        entry = {
            "district_id": district_id,
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "file": str(out_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "url": url,
            "license": "NASA POWER open data (cite NASA/POWER source terms)",
            "retrieved_at": retrieved_at,
            "sha256": sha256_file(out_file),
            "bytes": out_file.stat().st_size,
            "status": status,
            **stats,
        }
        manifest_map[district_id] = {
            k: entry[k]
            for k in (
                "district_id",
                "name",
                "latitude",
                "longitude",
                "file",
                "url",
                "license",
                "retrieved_at",
                "sha256",
                "bytes",
            )
        }
        results.append(entry)
        print(
            f"    -> rows={stats['rows']} range={stats['min_date']}..{stats['max_date']} "
            f"missing_dates={stats['missing_dates']} dup_dates={stats['duplicate_dates']} "
            f"missing_vals(-999)={stats['missing_values']}",
            flush=True,
        )

    manifest_entries = [manifest_map[k] for k in sorted(manifest_map)]
    manifest_path.write_text(
        json.dumps(
            {
                "source": "NASA POWER Daily Point API",
                "community": COMMUNITY,
                "parameters": PARAMETERS,
                "start_date": START_DATE,
                "end_date": END_DATE,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "files": manifest_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    expected_rows = len(
        pd.date_range(
            pd.to_datetime(START_DATE, format="%Y%m%d"),
            pd.to_datetime(END_DATE, format="%Y%m%d"),
            freq="D",
        )
    )
    bad_rows = [r["name"] for r in results if r["rows"] != expected_rows]
    total_missing = sum(r["total_missing_values"] for r in results)
    print("\n=== SUMMARY ===", flush=True)
    print(f"Districts processed: {len(results)} / {len(districts)}", flush=True)
    print(f"Expected rows per district: {expected_rows}", flush=True)
    print(f"Districts with row count mismatch: {len(bad_rows)} {bad_rows}", flush=True)
    print(f"Total -999/NaN values across all districts & parameters: {total_missing}", flush=True)
    print(f"Manifest saved: {manifest_path}", flush=True)
    print(f"Summary saved: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
