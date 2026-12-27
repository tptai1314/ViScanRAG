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


def download_stream(url: str, dst: Path, chunk_size: int = 1024 * 1024, max_retries: int = 5) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")

    for attempt in range(1, max_retries + 1):
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                if status == 206 and existing > 0:
                    mode = "ab"
                    content_range = resp.headers.get("Content-Range", "")
                    total = int(content_range.split("/")[-1]) if "/" in content_range and content_range.split("/")[-1].isdigit() else (existing + int(resp.headers.get("Content-Length", 0)))
                else:
                    mode = "wb"
                    existing = 0
                    total = int(resp.headers.get("Content-Length", 0))

                received = existing
                with open(part, mode) as f, tqdm(
                    total=total,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    desc=dst.as_posix(),
                ) as bar:
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        f.write(buf)
                        received += len(buf)
                        bar.update(len(buf))

            if total > 0 and received < total:
                raise IOError(f"Truncated download: got {received}/{total} bytes")
            part.replace(dst)
            return
        except Exception as exc:
            if attempt >= max_retries:
                raise RuntimeError(f"Failed downloading {url} after {max_retries} attempts: {exc}") from exc
            print(f"[WARN] Download interrupted ({exc}); retrying {attempt}/{max_retries}...")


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
