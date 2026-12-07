"""Download large image archives for ViOCRVQA (6.2 GB) and ViTextVQA (5.3 GB).

Usage:
    python -m src.data.download_external --datasets viocrvqa vitextvqa
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from tqdm import tqdm

ARCHIVES = {
    "viocrvqa": (
        "https://huggingface.co/datasets/nhonhoccode/ViOCRVQA/resolve/main/images.zip",
        Path("data/external/viocrvqa/images.zip"),
    ),
    "vitextvqa": (
        "https://huggingface.co/datasets/nhonhoccode/ViTextVQA/resolve/main/images.zip",
        Path("data/external/vitextvqa/images.zip"),
    ),
}


def download_stream(url: str, dst: Path, chunk_size: int = 1024 * 1024) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        with open(dst, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dst.as_posix()
        ) as bar:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                f.write(buf)
                bar.update(len(buf))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download large external image archives for ViOCRVQA / ViTextVQA."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(ARCHIVES.keys()),
        default=list(ARCHIVES.keys()),
    )
    args = parser.parse_args()
    for name in args.datasets:
        url, dst = ARCHIVES[name]
        print(f"[INFO] Downloading {name} -> {dst}")
        download_stream(url, dst)
        print(f"[DONE] Saved {dst}")


if __name__ == "__main__":
    main()
