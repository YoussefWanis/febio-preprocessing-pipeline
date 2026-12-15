"""Optional helper to download Bath composite femur reference .feb files for comparison.

Reference dataset: University of Bath Research Data Archive (Sawbones composite femur FEBio models).
This script is optional and not required by the core preprocessing pipeline.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BATH_RECORD_URL = "https://researchdata.bath.ac.uk/"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optional downloader for Bath composite femur reference .feb archive."
    )
    parser.add_argument("--url", type=str, required=True, help="Direct download URL of the Bath .feb or .zip file")
    parser.add_argument("--out", type=str, default="data/bath_femur", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(args.url.split("?")[0]).name or "bath_femur_download.bin"
    dest = out_dir / filename
    print(f"Downloading {args.url} -> {dest} ...")
    urllib.request.urlretrieve(args.url, dest)
    print(f"Saved {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
