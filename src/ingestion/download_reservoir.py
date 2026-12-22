"""Download the weekly Tamil Nadu reservoir storage panel from Hugging Face.

Dataset: https://huggingface.co/datasets/nameissakthi/tn-water-panels
Files saved untouched under data/raw/reservoir/.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "reservoir"

REPO_BASE = "https://huggingface.co/datasets/nameissakthi/tn-water-panels/resolve/main"
FILES = [
    ("data/tn_reservoir_storage_weekly.csv", "tn_reservoir_storage_weekly.csv"),
    ("README.md", "README.md"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_files = []

    for remote_path, local_name in FILES:
        url = f"{REPO_BASE}/{remote_path}"
        out_path = OUT_DIR / local_name
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"SKIP {local_name} (already exists)")
            status = "skipped_existing"
        else:
            print(f"FETCH {url} -> {out_path}")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            tmp = out_path.with_suffix(out_path.suffix + ".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(out_path)
            status = "downloaded"

        manifest_files.append(
            {
                "file": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "url": url,
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
                "status": status,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source": "Hugging Face: nameissakthi/tn-water-panels",
                "files": manifest_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
