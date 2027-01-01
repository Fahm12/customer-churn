"""Download Online Retail II (45 MB) into data/raw/."""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def main() -> int:
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / "online_retail_II.xlsx"
    if target.exists():
        print(f"already there: {target}")
        return 0
    zip_path = raw / "online_retail_II.zip"
    subprocess.run(["curl", "-sL", "-o", str(zip_path), URL], check=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw)
    zip_path.unlink()
    print(f"downloaded: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
