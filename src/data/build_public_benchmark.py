"""Build the 100% published-dataset ViScanRAG benchmark corpus and QA JSONL.

Converts test splits of published benchmarks into a unified Multimodal RAG
evaluation suite (following the ViDoRe / VisRAG conversion protocol):
  - ViOCRVQA (Vietnamese typography / book covers)
  - ViInfographicVQA (Vietnamese charts / tables / visual layouts)
  - ViTextVQA (Vietnamese scene text)
  - MC-OCR 2021 (Real-world smartphone-captured Vietnamese receipts, no synthetic noise)
  - ViDoRe DocVQA (English PDF control benchmark for EN vs. VI degradation comparison)

Usage:
    python -m src.data.build_public_benchmark --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

GENERIC_PATTERNS = (
    "cuốn sách này tên gì",
    "tên cuốn sách này là gì",
    "tác giả của cuốn sách này là ai",
    "nhà xuất bản của cuốn sách này là gì",
    "sách này thuộc thể loại gì",
    "màu nền là gì",
)


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_retrievable_query(question: str, min_chars: int = 28) -> bool:
    q = " ".join(question.strip().lower().split())
    if len(q) < min_chars:
        return False
    for pat in GENERIC_PATTERNS:
        if q.startswith(pat) or q == pat + "?" or q == pat + " ?":
            return False
    return True


def _save_image_bytes(raw_bytes: bytes, out_path: Path) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.save(out_path)
        return rgb.size


def build_zip_vqa_subset(
    name: str,
    domain: str,
    split_json: Path,
    images_zip: Path,
    out_clean_dir: Path,
    max_images: int,
    max_queries: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = json.loads(split_json.read_text(encoding="utf-8"))
    id_to_fname = {int(im["id"]): im["filename"] for im in data["images"]}

    # Group annotations by image_id, preferring retrievable queries
    by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data["annotations"]:
        img_id = int(ann["image_id"])
        if img_id not in id_to_fname:
            continue
        q = str(ann.get("question", "")).strip()
        ans_list = ann.get("answers", [])
        ans = str(ans_list[0]).strip() if isinstance(ans_list, list) and ans_list else str(ans_list).strip()
        if not q or not ans:
            continue
        by_img[img_id].append({"question": q, "answer": ans, "ann_id": ann.get("id")})

    # Prioritize images that have at least one retrievable query
    good_img_ids = [
        iid for iid, anns in by_img.items()
        if any(is_retrievable_query(a["question"]) for a in anns)
    ]
    other_img_ids = [iid for iid in by_img if iid not in set(good_img_ids)]
    rng.shuffle(good_img_ids)
    rng.shuffle(other_img_ids)

    selected_ids = (good_img_ids + other_img_ids)[:max_images]
    out_dir = out_clean_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(images_zip, "r") as zf:
        zip_names = set(zf.namelist())
        for iid in tqdm(selected_ids, desc=f"Extracting {name}"):
            fname = id_to_fname[iid]
            member = f"images/{fname}" if f"images/{fname}" in zip_names else fname
            if member not in zip_names:
                continue

            image_key = f"{name}_{iid}"
            out_img = out_dir / f"{image_key}.png"
            w, h = _save_image_bytes(zf.read(member), out_img)

            corpus_rows.append(
                {
                    "image_id": image_key,
                    "source_dataset": name,
                    "domain": domain,
                    "language": "vi",
                    "degrade": True,
                    "clean_image": out_img.as_posix(),
                    "width": w,
                    "height": h,
                }
            )

            if len(qa_rows) < max_queries:
                anns = by_img[iid]
                retrievable = [a for a in anns if is_retrievable_query(a["question"])]
                chosen = retrievable[0] if retrievable else anns[0]
                qa_rows.append(
                    {
                        "qid": f"{name}_{len(qa_rows) + 1:03d}",
                        "source_dataset": name,
                        "domain": domain,
                        "language": "vi",
                        "question": chosen["question"],
                        "answer": chosen["answer"],
                        "evidence_images": [image_key],
                    }
                )

    return corpus_rows, qa_rows


def build_viinfographicvqa_subset(
    split_json: Path,
    cache_images_dir: Path,
    out_clean_dir: Path,
    max_images: int,
    max_queries: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items = json.loads(split_json.read_text(encoding="utf-8"))
    by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        img_path = it.get("image_path")
        if img_path and it.get("question") and it.get("answer"):
            by_img[img_path].append(it)

    img_paths = list(by_img.keys())
    rng.shuffle(img_paths)
    selected_paths = img_paths[:max_images]

    cache_images_dir.mkdir(parents=True, exist_ok=True)
    out_dir = out_clean_dir / "viinfographicvqa"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    base_url = "https://huggingface.co/datasets/duytranus/ViInfographicVQA/resolve/main"
    headers = {"User-Agent": "Mozilla/5.0"}

    for rel_path in tqdm(selected_paths, desc="Fetching ViInfographicVQA test"):
        stem = Path(rel_path).stem
        image_key = f"viinfographicvqa_{stem}"
        cached = cache_images_dir / Path(rel_path).name

        if not cached.exists():
            url = f"{base_url}/{rel_path}"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    cached.write_bytes(resp.read())
            except Exception as exc:
                print(f"[WARN] Skip {rel_path}: {exc}")
                continue

        out_img = out_dir / f"{image_key}.png"
        try:
            w, h = _save_image_bytes(cached.read_bytes(), out_img)
        except Exception as exc:
            print(f"[WARN] Corrupt image {cached}: {exc}")
            continue

        chosen = by_img[rel_path][0]
        element = chosen.get("element", "Infographic")
        corpus_rows.append(
            {
                "image_id": image_key,
                "source_dataset": "viinfographicvqa",
                "domain": f"infographic:{element}",
                "language": "vi",
                "degrade": True,
                "clean_image": out_img.as_posix(),
                "width": w,
                "height": h,
            }
        )

        if len(qa_rows) < max_queries:
            qa_rows.append(
                {
                    "qid": f"viinfo_{len(qa_rows) + 1:03d}",
                    "source_dataset": "viinfographicvqa",
                    "domain": f"infographic:{element}",
                    "language": "vi",
                    "question": str(chosen["question"]).strip(),
                    "answer": str(chosen["answer"]).strip(),
                    "evidence_images": [image_key],
                }
            )

    return corpus_rows, qa_rows


def build_mcocr_real_subset(
    external_mcocr_dir: Path,
    out_real_dir: Path,
    max_images: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dfs = []
    for split in ("test", "validation", "train"):
        p = external_mcocr_dir / f"{split}.parquet"
        if p.exists():
            dfs.append(pd.read_parquet(p))
    if not dfs:
        return [], []

    df = pd.concat(dfs, ignore_index=True).head(max_images)
    out_dir = out_real_dir / "mcocr_2021"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting MC-OCR 2021"):
        img_obj = row["image"]
        raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
        image_key = f"mcocr_{idx + 1:03d}"
        out_img = out_dir / f"{image_key}.png"
        w, h = _save_image_bytes(raw_bytes, out_img)

        corpus_rows.append(
            {
                "image_id": image_key,
                "source_dataset": "mcocr_2021",
                "domain": "real_receipt",
                "language": "vi",
                "degrade": False,
                "clean_image": out_img.as_posix(),
                "width": w,
                "height": h,
            }
        )

        try:
            gt = json.loads(row["ground_truth"]).get("gt_parse", {})
        except Exception:
            gt = {}

        so_hd = gt.get("sohoadon")
        mst = gt.get("MST")
        tong_tien = gt.get("TongTienAVAT")
        if so_hd and tong_tien is not None:
            id_desc = f"số {so_hd}" + (f" (MST {mst})" if mst else "")
            qa_rows.append(
                {
                    "qid": f"mcocr_{len(qa_rows) + 1:03d}",
                    "source_dataset": "mcocr_2021",
                    "domain": "real_receipt",
                    "language": "vi",
                    "question": f"Tổng tiền thanh toán (đã gồm VAT) trên hóa đơn {id_desc} là bao nhiêu?",
                    "answer": str(tong_tien),
                    "evidence_images": [image_key],
                }
            )

    return corpus_rows, qa_rows


def build_vidore_en_control(
    parquet_file: Path,
    out_clean_dir: Path,
    max_images: int,
    max_queries: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not parquet_file.exists():
        return [], []
    df = pd.read_parquet(parquet_file)
    indices = list(range(len(df)))
    rng.shuffle(indices)
    selected = indices[:max_images]

    out_dir = out_clean_dir / "vidore_docvqa_en"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []

    for idx in tqdm(selected, desc="Extracting ViDoRe DocVQA (EN Control)"):
        row = df.iloc[idx]
        img_obj = row["image"]
        raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
        qid_raw = str(row.get("questionId", idx))
        image_key = f"vidore_en_{qid_raw}"
        out_img = out_dir / f"{image_key}.png"
        w, h = _save_image_bytes(raw_bytes, out_img)

        corpus_rows.append(
            {
                "image_id": image_key,
                "source_dataset": "vidore_docvqa_en",
                "domain": "en_docvqa_control",
                "language": "en",
                "degrade": True,
                "clean_image": out_img.as_posix(),
                "width": w,
                "height": h,
            }
        )

        query = str(row.get("query", "")).strip()
        if query and len(qa_rows) < max_queries:
            ans = row.get("answer")
            qa_rows.append(
                {
                    "qid": f"vidore_en_{len(qa_rows) + 1:03d}",
                    "source_dataset": "vidore_docvqa_en",
                    "domain": "en_docvqa_control",
                    "language": "en",
                    "question": query,
                    "answer": "" if ans is None else str(ans),
                    "evidence_images": [image_key],
                }
            )

    return corpus_rows, qa_rows


def build_all(cfg: dict[str, Any], skip_viinfo_download: bool = False) -> None:
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)

    pages_dir = Path(cfg["paths"]["pages_dir"])
    clean_dir = pages_dir / "clean"
    real_dir = pages_dir / "real_scans"
    corpus_file = Path(cfg["paths"]["corpus_file"])
    qa_file = Path(cfg["paths"]["qa_file"])
    corpus_file.parent.mkdir(parents=True, exist_ok=True)

    pb = cfg["public_benchmark"]
    all_corpus: list[dict[str, Any]] = []
    all_qa: list[dict[str, Any]] = []

    if pb["viocrvqa"]["enabled"]:
        c, q = build_zip_vqa_subset(
            name="viocrvqa",
            domain="typography",
            split_json=Path(pb["viocrvqa"]["split_json"]),
            images_zip=Path(pb["viocrvqa"]["images_zip"]),
            out_clean_dir=clean_dir,
            max_images=int(pb["viocrvqa"]["max_images"]),
            max_queries=int(pb["viocrvqa"]["max_queries"]),
            rng=rng,
        )
        all_corpus.extend(c)
        all_qa.extend(q)

    if pb["vitextvqa"]["enabled"]:
        c, q = build_zip_vqa_subset(
            name="vitextvqa",
            domain="scene_text",
            split_json=Path(pb["vitextvqa"]["split_json"]),
            images_zip=Path(pb["vitextvqa"]["images_zip"]),
            out_clean_dir=clean_dir,
            max_images=int(pb["vitextvqa"]["max_images"]),
            max_queries=int(pb["vitextvqa"]["max_queries"]),
            rng=rng,
        )
        all_corpus.extend(c)
        all_qa.extend(q)

    if pb["viinfographicvqa"]["enabled"] and not skip_viinfo_download:
        c, q = build_viinfographicvqa_subset(
            split_json=Path(pb["viinfographicvqa"]["split_json"]),
            cache_images_dir=Path(pb["viinfographicvqa"]["images_dir"]),
            out_clean_dir=clean_dir,
            max_images=int(pb["viinfographicvqa"]["max_images"]),
            max_queries=int(pb["viinfographicvqa"]["max_queries"]),
            rng=rng,
        )
        all_corpus.extend(c)
        all_qa.extend(q)

    if pb["mcocr_2021"]["enabled"]:
        c, q = build_mcocr_real_subset(
            external_mcocr_dir=Path(pb["mcocr_2021"]["parquet_file"]).parent,
            out_real_dir=real_dir,
            max_images=int(pb["mcocr_2021"]["max_images"]),
        )
        all_corpus.extend(c)
        all_qa.extend(q)

    if pb["vidore_docvqa_en"]["enabled"]:
        c, q = build_vidore_en_control(
            parquet_file=Path(pb["vidore_docvqa_en"]["parquet_file"]),
            out_clean_dir=clean_dir,
            max_images=int(pb["vidore_docvqa_en"]["max_images"]),
            max_queries=int(pb["vidore_docvqa_en"]["max_queries"]),
            rng=rng,
        )
        all_corpus.extend(c)
        all_qa.extend(q)

    fieldnames = [
        "image_id",
        "source_dataset",
        "domain",
        "language",
        "degrade",
        "clean_image",
        "width",
        "height",
    ]
    with open(corpus_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_corpus)

    with open(qa_file, "w", encoding="utf-8") as f:
        for row in all_qa:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[DONE] Built published benchmark: {len(all_corpus)} corpus images -> {corpus_file}, "
        f"{len(all_qa)} QA queries -> {qa_file}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 100% published-dataset ViScanRAG benchmark."
    )
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--skip-viinfo-download",
        action="store_true",
        help="Skip downloading ViInfographicVQA test images.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_all(cfg, skip_viinfo_download=args.skip_viinfo_download)


if __name__ == "__main__":
    main()
