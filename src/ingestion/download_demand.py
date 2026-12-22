"""Download Istanbul daily water intake & consumption dataset (Module 4 proxy).

Primary attempted source: https://data.ibb.gov.tr/api/3/action/package_search
  (SSL handshake timed out from this environment).
Mirror used: Kaggle public dataset sourced from IBB Open Data Portal:
  https://www.kaggle.com/datasets/fatihardazengin/istanbul-daily-water-intake-and-consumption-data

Saves extracted CSV untouched to data/raw/demand/ and records manifest.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "demand"
DATASET_PAGE_URL = "https://www.kaggle.com/datasets/fatihardazengin/istanbul-daily-water-intake-and-consumption-data"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/fatihardazengin/istanbul-daily-water-intake-and-consumption-data"
CSV_NAME = "Istanbul_BarrageIntakeandConsumption.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / CSV_NAME

    if out_csv.exists() and out_csv.stat().st_size > 0:
        print(f"SKIP {out_csv} (already exists)")
        status = "skipped_existing"
    else:
        print(f"FETCH {DOWNLOAD_URL}")
        resp = requests.get(DOWNLOAD_URL, allow_redirects=True, timeout=60)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            names = zf.namelist()
            print(f"Archive contains: {names}")
            target = CSV_NAME if CSV_NAME in names else [n for n in names if n.lower().endswith(".csv")][0]
            data = zf.read(target)
        out_csv = OUT_DIR / Path(target).name
        tmp = out_csv.with_suffix(".csv.tmp")
        tmp.write_bytes(data)
        tmp.replace(out_csv)
        status = "downloaded"

    manifest = {
        "label": "Istanbul proxy",
        "original_source": "Istanbul Metropolitan Municipality (IBB) Open Data Portal (data.ibb.gov.tr)",
        "primary_attempt_note": "Direct CKAN API query to data.ibb.gov.tr timed out during SSL handshake (25s).",
        "dataset_page_url": DATASET_PAGE_URL,
        "download_url": DOWNLOAD_URL,
        "licence": "Verify on Kaggle dataset page (IBB Open Data Portal origin; public mirror on Kaggle)",
        "file": str(out_csv.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "bytes": out_csv.stat().st_size,
        "sha256": sha256_file(out_csv),
        "status": status,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {out_csv} ({manifest['bytes']} bytes, sha256={manifest['sha256']})")
    print(f"Saved manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
