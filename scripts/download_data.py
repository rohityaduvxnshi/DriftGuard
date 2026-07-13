"""Fetch the UCI Bike Sharing dataset and extract hour.csv into data/raw/.

Tries the current UCI URL first, then the legacy mirror. The dataset is a zip
containing hour.csv + day.csv + Readme.txt; we only need hour.csv.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
TARGET = RAW_DIR / "hour.csv"

URLS = [
    "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip",
]
HEADERS = {"User-Agent": "DriftGuard/1.0 (student MLOps project)"}


def download() -> Path:
    if TARGET.exists():
        print(f"hour.csv already present at {TARGET} — skipping download.")
        return TARGET

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in URLS:
        try:
            print(f"Downloading {url} ...")
            resp = requests.get(url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                name = next(n for n in zf.namelist() if n.endswith("hour.csv"))
                TARGET.write_bytes(zf.read(name))
            print(f"Wrote {TARGET} ({TARGET.stat().st_size:,} bytes).")
            return TARGET
        except Exception as e:  # noqa: BLE001 — try next mirror on any failure
            print(f"  failed: {e}")
            last_err = e
    raise SystemExit(f"All download URLs failed. Last error: {last_err}")


if __name__ == "__main__":
    download()
    sys.exit(0)
