"""Fetch the UCI Bike Sharing hourly dataset if it is not on disk yet."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def ensure_data(path: str | Path) -> Path:
    """Return ``path``, downloading ``hour.csv`` there first when it is missing."""
    out = Path(path)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as resp:  # noqa: S310 - fixed https URL
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        out.write_bytes(zf.read("hour.csv"))
    return out
