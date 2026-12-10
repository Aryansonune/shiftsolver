"""Download the real UCI Bike Sharing hourly dataset (17,379 hourly rows, 2011-2012).

Source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
Run:    python scripts/download_data.py
Output: data/raw/hour.csv
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
OUT = Path("data/raw/hour.csv")


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as resp:  # noqa: S310 - fixed https URL
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        OUT.write_bytes(zf.read("hour.csv"))
    print(f"Saved {OUT} ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
