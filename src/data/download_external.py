"""Download external published dataset archives for ViScanRAG v2.0.

Supported downloads:
  - viocrvqa:         ViOCRVQA image archive (mirror verified 100% match to official test split)
  - vitextvqa:        ViTextVQA image archive (mirror verified 100% match to official test split)
  - vidore_infovqa:   Official ViDoRe InfographicVQA test split (500 EN infographics, ~219 MB)

Note on official author repositories:
  - ViOCRVQA:         qhnhynmm/ViOCRVQA-Dataset | huyhuy123/ViOCRVQA (UIT, Multimedia Systems 2025)
  - ViTextVQA:        minhquan6203/ViTextVQA (UIT, ESWA 2025)
  - ViInfographicVQA: duytranus/ViInfographicVQA (AI VIETNAM Lab & NEU, AAAIW 2026)
  - ViDoRe InfoVQA:   vidore/infovqa_test_subsampled (ICLR 2025 / WACV 2022)
  - MC-OCR 2021:      Download authentic RIVF 2021 dataset via Kaggle CLI:
                      kaggle datasets download -d domixi1989/vietnamese-receipts-mc-ocr-2021 -p data/external/mcocr_2021_official --unzip

Usage:
    python -m src.data.download_external --datasets vidore_infovqa
    python -m src.data.download_external --datasets viocrvqa vitextvqa vidore_infovqa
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
    "vidore_infovqa": (
        "https://huggingface.co/datasets/vidore/infovqa_test_subsampled/resolve/main/data/test-00000-of-00001.parquet",
        Path("data/external/vidore_infovqa/test.parquet"),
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
        description="Download published dataset files for ViScanRAG v2.0."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(ARCHIVES.keys()),
        default=["vidore_infovqa"],
    )
    args = parser.parse_args()
    for name in args.datasets:
        url, dst = ARCHIVES[name]
        if dst.exists() and dst.stat().st_size > 0:
            print(f"[SKIP] Already exists: {dst} ({dst.stat().st_size:,} bytes)")
            continue
        print(f"[INFO] Downloading {name} -> {dst}")
        download_stream(url, dst)
        print(f"[DONE] Saved {dst}")


if __name__ == "__main__":
    main()
