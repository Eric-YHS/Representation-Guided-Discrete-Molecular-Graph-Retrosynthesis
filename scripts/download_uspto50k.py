#!/usr/bin/env python3
"""
Download USPTO-50k split CSVs into the expected directory structure.

Outputs:
  data/uspto50k/raw/uspto50k_train.csv
  data/uspto50k/raw/uspto50k_val.csv
  data/uspto50k/raw/uspto50k_test.csv
"""

from __future__ import annotations

import argparse
import os
import tempfile
import urllib.request
from pathlib import Path


ZENODO_RECORD = "8114657"
FILES = ("uspto50k_train.csv", "uspto50k_val.csv", "uspto50k_test.csv")


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=dst.name + ".", dir=str(dst.parent))
    os.close(tmp_fd)
    tmp = Path(tmp_path)

    try:
        with urllib.request.urlopen(url) as response, tmp.open("wb") as f:
            total = response.headers.get("Content-Length")
            total_size = int(total) if total and total.isdigit() else None

            try:
                from tqdm import tqdm  # type: ignore

                pbar = tqdm(
                    total=total_size,
                    unit="B",
                    unit_scale=True,
                    desc=dst.name,
                )
            except Exception:
                pbar = None

            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                if pbar is not None:
                    pbar.update(len(chunk))

            if pbar is not None:
                pbar.close()

        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("data/uspto50k/raw"),
        help="Output directory for the split CSVs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files.",
    )
    args = parser.parse_args()

    base = f"https://zenodo.org/record/{ZENODO_RECORD}/files/{{fname}}?download=1"

    for fname in FILES:
        url = base.format(fname=fname)
        dst = args.out_dir / fname
        if dst.exists() and not args.overwrite:
            print(f"Skip (exists): {dst}")
            continue
        print(f"Downloading {fname} ...")
        download(url, dst)
        print(f"Saved: {dst}")


if __name__ == "__main__":
    main()

