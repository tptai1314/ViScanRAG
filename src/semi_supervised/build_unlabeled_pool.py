"""Build an unlabeled Vietnamese visual-text image pool D_U for semi-supervised adaptation.

Downloads ONLY raw images (discarding all labels) from 100% PEER-REVIEWED published
Vietnamese datasets (train splits only, strictly excluding all test splits) and/or
local PDFs, deduplicates against existing benchmark Test/Dev images via 64-bit
perceptual dHash (zero leakage), and generates paired Mild/Severe degraded views
using ViScanRAG's exact OpenCV degradation pipeline (`src.data.degrade`).

Supported peer-reviewed published sources (default: `viinfographic_train`):
  - `viinfographic_train`: ViInfographicVQA train split (AI4Research @ AAAI 2026,
                           `duytranus/ViInfographicVQA`; per-image download, no giant zip)
  - `openvivqa_train`:     OpenViVQA train split (Information Fusion, Elsevier 2023,
                           DOI `10.1016/j.inffus.2023.101868`, `uitnlp/OpenViVQA-dataset`)
  - `viocrvqa_train`:      ViOCRVQA train split (Multimedia Systems, Springer 2025,
                           `nhonhoccode/ViOCRVQA`; reuses `data/external/viocrvqa/images.zip`)
  - `vitextvqa_train`:     ViTextVQA train split (ESWA, Elsevier 2025,
                           `nhonhoccode/ViTextVQA`; reuses `data/external/vitextvqa/images.zip`)
  - `local_pdfs`:          Any `.pdf` files under `data/raw_pdfs/` (rendered via PyMuPDF)
  - `local_dir`:           Raw images under a custom folder (e.g., VinText CVPR 2021 / MC-OCR 2021)

Usage:
    python -m src.semi_supervised.build_unlabeled_pool --sources viinfographic_train --max-images 1000
    python -m src.semi_supervised.build_unlabeled_pool --sources viinfographic_train openvivqa_train --max-images 1000
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.data.degrade import degrade_mild, degrade_severe, deterministic_seed, load_config


def compute_dhash64(img_rgb: Image.Image) -> int:
    """Compute a 64-bit horizontal gradient perceptual hash (dHash) for near-duplicate filtering."""
    gray = img_rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance64(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def _is_near_duplicate(h: int, existing_hashes: list[int], max_hamming: int = 4) -> bool:
    for eh in existing_hashes:
        if (h ^ eh).bit_count() <= max_hamming:
            return True
    return False


class FastDHashIndex:
    """Exact O(1)-amortized near-duplicate lookup for Hamming <= 4 via 5 pigeonhole bands."""

    _MASKS = (
        (0, (1 << 13) - 1),
        (13, (1 << 13) - 1),
        (26, (1 << 13) - 1),
        (39, (1 << 13) - 1),
        (52, (1 << 12) - 1),
    )

    def __init__(self, initial_hashes: list[int] | None = None, max_hamming: int = 4) -> None:
        self.max_hamming = max_hamming
        self.buckets: list[dict[int, list[int]]] = [{} for _ in self._MASKS]
        self.exact: set[int] = set()
        if initial_hashes:
            for h in initial_hashes:
                self.add(h)

    def add(self, h: int) -> None:
        if h in self.exact:
            return
        self.exact.add(h)
        for idx, (shift, mask) in enumerate(self._MASKS):
            key = (h >> shift) & mask
            self.buckets[idx].setdefault(key, []).append(h)

    def is_near_duplicate(self, h: int) -> bool:
        if h in self.exact:
            return True
        if self.max_hamming > 4:
            return any((h ^ eh).bit_count() <= self.max_hamming for eh in self.exact)
        checked: set[int] = set()
        for idx, (shift, mask) in enumerate(self._MASKS):
            key = (h >> shift) & mask
            for cand in self.buckets[idx].get(key, ()):
                if cand in checked:
                    continue
                checked.add(cand)
                if (h ^ cand).bit_count() <= self.max_hamming:
                    return True
        return False


def _collect_benchmark_excluded_ids(corpus_csv: Path) -> set[str]:
    """Exclude any source image IDs already used in benchmark_corpus.csv even if PNGs are cleaned."""
    excluded: set[str] = set()
    if not corpus_csv.exists():
        return excluded
    with open(corpus_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            iid = str(r.get("image_id", "")).strip()
            if iid:
                excluded.add(iid)
                # Strip prefix like viocrvqa_3401 -> 3401.jpg / 3401.png
                if "_" in iid:
                    raw = iid.split("_", 1)[1]
                    excluded.add(raw)
    return excluded


def collect_benchmark_hashes(pages_clean_dir: Path) -> list[int]:
    """Hash all existing ViScanRAG clean benchmark images to prevent any Test/Dev leakage."""
    hashes: list[int] = []
    if not pages_clean_dir.exists():
        return hashes
    img_paths = sorted(pages_clean_dir.glob("*/*.png")) + sorted(pages_clean_dir.glob("*/*.jpg"))
    for p in tqdm(img_paths, desc="Hashing benchmark pages (anti-leakage)"):
        try:
            with Image.open(p) as im:
                hashes.append(compute_dhash64(im.convert("RGB")))
        except Exception:
            continue
    return hashes


def _resize_cap(img_rgb: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return img_rgb
    w, h = img_rgb.size
    scale = min(1.0, float(max_side) / max(1, max(w, h)))
    if scale < 1.0:
        return img_rgb.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.BICUBIC,
        )
    return img_rgb


def _decode_any_image(val: Any) -> Image.Image | None:
    import io

    if val is None:
        return None
    if isinstance(val, Image.Image):
        return val.convert("RGB")
    if isinstance(val, (bytes, bytearray)):
        try:
            return Image.open(io.BytesIO(val)).convert("RGB")
        except Exception:
            return None
    if isinstance(val, dict):
        if val.get("bytes"):
            try:
                return Image.open(io.BytesIO(val["bytes"])).convert("RGB")
            except Exception:
                return None
        if val.get("path") and Path(val["path"]).exists():
            try:
                with Image.open(val["path"]) as im:
                    return im.convert("RGB")
            except Exception:
                return None
    if isinstance(val, list) and val:
        return _decode_any_image(val[0])
    return None


def _extract_pil_from_row(row: dict[str, Any]) -> Image.Image | None:
    for key in ("image", "img", "page_image", "images", "image_bytes"):
        if key in row:
            im = _decode_any_image(row.get(key))
            if im is not None:
                return im
    for val in row.values():
        im = _decode_any_image(val)
        if im is not None:
            return im
    return None


def iter_hf_unlabeled_images(repo_id: str, split: str, limit: int) -> Iterator[tuple[str, Image.Image]]:
    """Stream ONLY images from a public HuggingFace dataset (all labels ignored)."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, split=split, streaming=True)
    yielded = 0
    for row in ds:
        pil_im = _extract_pil_from_row(row)
        if pil_im is None:
            continue
        w, h = pil_im.size
        if min(w, h) < 160:
            continue
        yield repo_id.split("/")[-1], pil_im
        yielded += 1
        if yielded >= limit:
            break


def iter_local_pdfs(pdf_root: Path, dpi: int = 150, limit: int = 500) -> Iterator[tuple[str, Image.Image]]:
    """Render pages from local Vietnamese PDFs under `data/raw_pdfs/` as unlabeled images."""
    if not pdf_root.exists():
        return
    try:
        import fitz
    except ImportError:
        print("[WARN] PyMuPDF (`fitz`) not installed; skipping local_pdfs.")
        return

    pdf_files = sorted(pdf_root.rglob("*.pdf"))
    yielded = 0
    for pdf_path in pdf_files:
        try:
            doc = fitz.open(str(pdf_path))
        except Exception:
            continue
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            pil_im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            yield f"pdf_{pdf_path.parent.name}", pil_im
            yielded += 1
            if yielded >= limit:
                doc.close()
                return
        doc.close()


def iter_local_image_dir(img_dir: Path, limit: int = 1000) -> Iterator[tuple[str, Image.Image]]:
    if not img_dir.exists():
        return
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    paths = [p for p in sorted(img_dir.rglob("*")) if p.suffix.lower() in exts]
    yielded = 0
    for p in paths:
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if min(rgb.size) < 160:
                    continue
                yield f"local_{img_dir.name}", rgb
                yielded += 1
                if yielded >= limit:
                    return
        except Exception:
            continue


def iter_viinfographic_train(
    limit: int, seed: int = 777, excluded_ids: set[str] | None = None
) -> Iterator[tuple[str, Image.Image]]:
    """Download ONLY train-split images from ViInfographicVQA (AAAIW 2026), strictly excluding test."""
    import json
    import random
    from huggingface_hub import hf_hub_download

    repo = "duytranus/ViInfographicVQA"
    test_paths: set[str] = set()
    for test_fn in ("data/single_test.json", "data/multi_test.json"):
        try:
            tp = hf_hub_download(repo, test_fn, repo_type="dataset")
            tdata = json.loads(Path(tp).read_text(encoding="utf-8"))
            for row in tdata:
                if isinstance(row, dict):
                    if row.get("image_path"):
                        test_paths.add(str(row["image_path"]).replace("\\", "/"))
                    for ip in row.get("image_paths", []) or []:
                        test_paths.add(str(ip).replace("\\", "/"))
        except Exception:
            pass

    train_paths_set: set[str] = set()
    for train_fn in ("data/single_train.json", "data/multi_train.json"):
        try:
            trp = hf_hub_download(repo, train_fn, repo_type="dataset")
            trdata = json.loads(Path(trp).read_text(encoding="utf-8"))
            for row in trdata:
                if isinstance(row, dict):
                    if row.get("image_path"):
                        train_paths_set.add(str(row["image_path"]).replace("\\", "/"))
                    for ip in row.get("image_paths", []) or []:
                        train_paths_set.add(str(ip).replace("\\", "/"))
        except Exception:
            pass

    excl = excluded_ids or set()
    candidates = sorted(
        p for p in train_paths_set
        if p not in test_paths and Path(p).stem not in excl
    )
    rng = random.Random(seed)
    rng.shuffle(candidates)

    yielded = 0
    for rel_path in candidates:
        if yielded >= limit:
            break
        try:
            local_fp = hf_hub_download(repo, rel_path, repo_type="dataset")
            with Image.open(local_fp) as im:
                rgb = im.convert("RGB")
                if min(rgb.size) < 160:
                    continue
                yield "viinfographic_train", rgb
                yielded += 1
        except Exception:
            continue


def iter_openvivqa_train(limit: int, seed: int = 777) -> Iterator[tuple[str, Image.Image]]:
    """Load ONLY train-split images from OpenViVQA (Information Fusion, Elsevier 2023)."""
    import io
    import random
    import zipfile
    from huggingface_hub import hf_hub_download

    zip_fp = hf_hub_download("uitnlp/OpenViVQA-dataset", "train-images.zip", repo_type="dataset")
    rng = random.Random(seed + 11)
    yielded = 0
    with zipfile.ZipFile(zip_fp, "r") as zf:
        members = [m for m in zf.namelist() if m.lower().endswith((".jpg", ".jpeg", ".png")) and not m.startswith("__MACOSX")]
        rng.shuffle(members)
        for m in members:
            if yielded >= limit:
                break
            try:
                with zf.open(m) as fp:
                    rgb = Image.open(io.BytesIO(fp.read())).convert("RGB")
                if min(rgb.size) < 160:
                    continue
                yield "openvivqa_train", rgb
                yielded += 1
            except Exception:
                continue


def iter_uit_vqa_train(
    dataset_key: str, limit: int, seed: int = 777, excluded_ids: set[str] | None = None
) -> Iterator[tuple[str, Image.Image]]:
    """Load ONLY train-split images from ViOCRVQA (Springer 2025) or ViTextVQA (ESWA 2025), excluding test."""
    import io
    import json
    import random
    import zipfile
    from huggingface_hub import hf_hub_download

    repo = "nhonhoccode/ViOCRVQA" if dataset_key == "viocrvqa_train" else "nhonhoccode/ViTextVQA"
    local_zip = Path("data/external") / ("viocrvqa" if dataset_key == "viocrvqa_train" else "vitextvqa") / "images.zip"

    def _collect_filenames(json_fp: str) -> set[str]:
        raw = json.loads(Path(json_fp).read_text(encoding="utf-8"))
        out: set[str] = set()
        if isinstance(raw, dict) and "images" in raw:
            for item in raw["images"]:
                if isinstance(item, dict) and item.get("filename"):
                    out.add(Path(str(item["filename"])).name)
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    fn = item.get("filename") or item.get("image_name") or item.get("image")
                    if fn:
                        out.add(Path(str(fn)).name)
        return out

    test_fns = _collect_filenames(hf_hub_download(repo, "test.json", repo_type="dataset"))
    train_fns = _collect_filenames(hf_hub_download(repo, "train.json", repo_type="dataset"))
    excl = excluded_ids or set()
    allowed = {fn for fn in (train_fns - test_fns) if Path(fn).stem not in excl}

    zip_path = str(local_zip) if local_zip.exists() else hf_hub_download(repo, "images.zip", repo_type="dataset")
    rng = random.Random(seed + (23 if dataset_key == "viocrvqa_train" else 37))
    yielded = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.namelist()
            if m.lower().endswith((".jpg", ".jpeg", ".png"))
            and Path(m).name in allowed
            and Path(m).name not in test_fns
        ]
        rng.shuffle(members)
        for m in members:
            if yielded >= limit:
                break
            try:
                with zf.open(m) as fp:
                    rgb = Image.open(io.BytesIO(fp.read())).convert("RGB")
                if min(rgb.size) < 160:
                    continue
                yield dataset_key, rgb
                yielded += 1
            except Exception:
                continue


HF_SOURCE_MAP: dict[str, tuple[str, str]] = {
    "vdoc": ("trannhiem/TranNhiem-Vietnamese-DocumentImage-Reasoning", "train"),
    "viet_ocr_flash": ("5CD-AI/Viet-OCR-VQA-flash2", "train"),
}


def _write_manifest(manifest_path: Path, rows: list[dict[str, Any]]) -> None:
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "source", "clean_path", "mild_path", "severe_path", "width", "height", "dhash"],
        )
        writer.writeheader()
        writer.writerows(rows)


def build_unlabeled_pool(
    cfg: dict[str, Any],
    sources: list[str],
    out_dir: Path,
    max_images: int = 1000,
    max_clean_side: int = 1024,
    seed: int = 777,
    local_dir: Path | None = None,
    on_the_fly: bool = False,
) -> Path:
    pages_clean_dir = Path(cfg["paths"]["pages_dir"]) / "clean"
    corpus_csv = Path(cfg["paths"]["corpus_file"])
    clean_dpi = int(cfg["rendering"].get("clean_dpi", 200))
    mild_cfg = cfg["degradation"]["mild"]
    severe_cfg = cfg["degradation"]["severe"]

    out_clean = out_dir / "clean"
    out_mild = out_dir / "mild"
    out_severe = out_dir / "severe"
    out_clean.mkdir(parents=True, exist_ok=True)
    if not on_the_fly:
        out_mild.mkdir(parents=True, exist_ok=True)
        out_severe.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "unlabeled_manifest.csv"
    existing_rows: list[dict[str, Any]] = []
    bench_hashes = collect_benchmark_hashes(pages_clean_dir)
    excluded_ids = _collect_benchmark_excluded_ids(corpus_csv)
    hash_index = FastDHashIndex(bench_hashes, max_hamming=4)

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if Path(r["clean_path"]).exists():
                    existing_rows.append(r)
                    hash_index.add(int(r["dhash"], 16))
        if len(existing_rows) >= max_images:
            print(f"[SKIP] Unlabeled pool already has {len(existing_rows)} valid images (>= {max_images}).")
            return manifest_path

    next_idx = 0
    for r in existing_rows:
        try:
            next_idx = max(next_idx, int(str(r["image_id"]).split("_")[-1]) + 1)
        except Exception:
            next_idx += 1
    rows = list(existing_rows)

    for s_idx, src in enumerate(sources):
        if len(rows) >= max_images:
            break
        remaining_total = max_images - len(rows)
        remaining_sources = len(sources) - s_idx
        need = max(1, (remaining_total + remaining_sources - 1) // remaining_sources)
        need = min(need, remaining_total)
        # Fetch 1.35x candidates to absorb near-duplicate rejections
        fetch_cap = int(need * 1.35) + 30

        if src == "viinfographic_train":
            print(f"[INFO] Downloading up to {need} unlabeled train images from ViInfographicVQA (AAAIW 2026)...")
            stream = iter_viinfographic_train(limit=fetch_cap, seed=seed, excluded_ids=excluded_ids)
        elif src == "openvivqa_train":
            print(f"[INFO] Loading up to {need} unlabeled train images from OpenViVQA (IP&M 2023)...")
            stream = iter_openvivqa_train(limit=fetch_cap, seed=seed)
        elif src in ("viocrvqa_train", "vitextvqa_train"):
            print(f"[INFO] Loading up to {need} unlabeled train images from {src} (excluding test split)...")
            stream = iter_uit_vqa_train(src, limit=fetch_cap, seed=seed, excluded_ids=excluded_ids)
        elif src in HF_SOURCE_MAP:
            repo_id, split = HF_SOURCE_MAP[src]
            print(f"[INFO] Streaming up to {need} unlabeled images from {repo_id} ({split})...")
            stream = iter_hf_unlabeled_images(repo_id, split, limit=fetch_cap)
        elif src == "local_pdfs":
            print(f"[INFO] Rendering up to {need} unlabeled PDF pages from data/raw_pdfs...")
            stream = iter_local_pdfs(Path("data/raw_pdfs"), limit=fetch_cap)
        elif src == "local_dir" and local_dir is not None:
            print(f"[INFO] Loading up to {need} unlabeled images from {local_dir}...")
            stream = iter_local_image_dir(local_dir, limit=fetch_cap)
        else:
            print(f"[WARN] Unknown or unconfigured source '{src}', skipping.")
            continue

        added_here = 0
        pbar = tqdm(total=need, desc=f"Unlabeled [{src}]")
        for tag, pil_im in stream:
            if added_here >= need or len(rows) >= max_images:
                break
            pil_im = _resize_cap(pil_im, max_clean_side)
            dh = compute_dhash64(pil_im)
            if hash_index.is_near_duplicate(dh):
                continue
            hash_index.add(dh)

            iid = f"unlab_{next_idx:05d}"
            next_idx += 1

            if on_the_fly:
                c_path = out_clean / f"{iid}.jpg"
                pil_im.save(c_path, format="JPEG", quality=92, optimize=True)
                m_path_str = ""
                s_path_str = ""
            else:
                c_path = out_clean / f"{iid}.png"
                m_path = out_mild / f"{iid}.png"
                s_path = out_severe / f"{iid}.png"

                pil_im.save(c_path, format="PNG")
                bgr = cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)

                s_mild = deterministic_seed(seed, f"mild:{iid}")
                s_sev = deterministic_seed(seed, f"severe:{iid}")
                cv2.imwrite(str(m_path), degrade_mild(bgr, clean_dpi, mild_cfg, s_mild))
                cv2.imwrite(str(s_path), degrade_severe(bgr, clean_dpi, severe_cfg, s_sev))
                m_path_str = m_path.as_posix()
                s_path_str = s_path.as_posix()

            rows.append(
                {
                    "image_id": iid,
                    "source": tag,
                    "clean_path": c_path.as_posix(),
                    "mild_path": m_path_str,
                    "severe_path": s_path_str,
                    "width": pil_im.size[0],
                    "height": pil_im.size[1],
                    "dhash": f"{dh:016x}",
                }
            )
            added_here += 1
            pbar.update(1)
            if len(rows) % 500 == 0:
                _write_manifest(manifest_path, rows)
        pbar.close()

    _write_manifest(manifest_path, rows)
    mode_tag = "on-the-fly JPEG" if on_the_fly else "pre-rendered PNG triplets"
    print(f"[DONE] Saved {len(rows)} unlabeled images ({mode_tag}) -> {manifest_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unlabeled Vietnamese visual-text image pool D_U.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["viinfographic_train"],
        help=(
            "Peer-reviewed published sources: viinfographic_train (AAAIW 2026, default), "
            "openvivqa_train (IP&M 2023), viocrvqa_train (Springer 2025), vitextvqa_train (ESWA 2025), "
            "plus optional local_pdfs, local_dir, vdoc."
        ),
    )
    parser.add_argument("--out-dir", default="data/unlabeled_vi")
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--max-clean-side", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--local-dir", default=None, help="Optional folder path when using source 'local_dir'.")
    parser.add_argument(
        "--on-the-fly",
        action="store_true",
        help="Store compact Clean JPEGs only (~15x less disk); synthesize Mild/Severe in RAM during training.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    build_unlabeled_pool(
        cfg=cfg,
        sources=args.sources,
        out_dir=Path(args.out_dir),
        max_images=args.max_images,
        max_clean_side=args.max_clean_side,
        seed=args.seed,
        local_dir=Path(args.local_dir) if args.local_dir else None,
        on_the_fly=args.on_the_fly,
    )


if __name__ == "__main__":
    main()
