"""Build the 100% published-dataset ViScanRAG benchmark corpus and QA JSONL.

Converts test splits of peer-reviewed published benchmarks into a unified
Multimodal RAG evaluation suite (following the ViDoRe / VisRAG conversion protocol):
  - ViOCRVQA (Multimedia Systems 2025 — Vietnamese typography / book covers)
  - ViInfographicVQA (AAAIW 2026 — Vietnamese charts / tables / visual layouts)
  - ViTextVQA (Expert Systems with Applications 2025 — Vietnamese scene text)
  - ViDoRe DocVQA (ICLR 2025 / WACV 2021 — English PDF control benchmark)

Usage:
    python -m src.data.build_public_benchmark --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

VIOCRVQA_TITLE_PATTERNS = (
    "tên gọi",
    "tên đầy đủ",
    "tựa đề",
    "tiêu đề",
    "tên cuốn sách",
    "tên của cuốn sách",
    "cuốn sách này tên",
    "cuốn sách này có tên",
    "tên sách",
    "tựa sách",
    "tên tác phẩm",
)

VIOCRVQA_GENRE_PATTERNS = (
    "thể loại",
    "phân loại",
    "rơi vào loại",
    "thuộc loại",
)

VIOCRVQA_DEICTIC_RE = re.compile(
    r"\b(cuốn sách này|quyển sách này|tác phẩm này|sách này|cuốn sách|quyển sách|tác phẩm)\b",
    re.IGNORECASE,
)

VITEXTVQA_BANNED_SUBSTRINGS = (
    "này",
    "đây là",
    "trong ảnh",
    "trong hình",
    "hình ảnh",
    "bức ảnh",
    "bức hình",
    "tấm hình",
    "bên trái",
    "bên phải",
    "chính giữa",
    "ở giữa",
    "phía trên",
    "phía dưới",
    "phía trước",
    "phía sau",
    "trước mặt",
    "đằng sau",
    "đằng trước",
    "bên dưới",
    "bên trên",
    "của cửa hàng",
    "của của hàng",
    "của tiệm",
    "của quán",
    "của nhà hàng",
    "của tòa nhà",
    "bảng hiệu",
    "tấm bảng",
    "biển hiệu",
    "biển báo",
    "bảng quảng cáo",
    "người đàn ông",
    "người phụ nữ",
    "cô gái",
    "chàng trai",
    "mọi người",
    "đứa trẻ",
    "chiếc xe",
    "cái xe",
    "ngôi nhà",
    "tòa nhà",
    "màu gì",
    "màu sắc",
    "làm việc từ",
    "mở cửa từ",
    "đóng cửa",
    "wedsite",
    "website của",
    "trang web của",
    "địa chỉ ở đâu",
    "số điện thoại là gì",
    "số điện thoại ở",
    "quảng cáo",
    "khuyến mại",
    "khuyến mãi",
    "nói về gì",
)

VITEXTVQA_ENTITY_RE = re.compile(
    r"\b(công ty|quán|tiệm|cửa hàng|nhà hàng|ngân hàng|bệnh viện|trường|khách sạn|"
    r"trung tâm|siêu thị|nhà sách|đại học|học viện|bảo tàng|chùa|nhà thờ|phố|đường|"
    r"quận|thành phố|tỉnh|cà phê|cafe|café|coffee|phở|bún|trà sữa|spa|salon|studio|"
    r"clinic|mart|shop|store|hotel|bank|plaza|tower|center|centre)\s+"
    r"(?!này|đó|kia|nào|gì|có|bán|là|ở|được|đang|tên|nằm|trong|trên|dưới|của|với|"
    r"và|cho|từ|đến|mở|đóng|làm|mang|để|thuộc|do|bên|sau|trước|nói|nhỏ|lớn|đẹp|mới|"
    r"cũ|đầu|cuối|chính|phụ|tổng|tập|về|khi|hay|hoặc|tại|theo|như|còn|chỉ|đều|cũng)"
    r"[a-zA-ZÀ-ỹ0-9]{2,}",
    re.IGNORECASE,
)

GENERIC_INFOGRAPHIC_PREFIXES = (
    "nhãn hiệu sản phẩm",
    "màu nền",
    "bức ảnh này",
    "hình ảnh này",
)


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _is_viocrvqa_title_q(question: str) -> bool:
    q = question.strip().lower()
    return any(p in q for p in VIOCRVQA_TITLE_PATTERNS)


def _is_viocrvqa_genre_q(question: str) -> bool:
    q = question.strip().lower()
    return any(p in q for p in VIOCRVQA_GENRE_PATTERNS)


def decontextualize_viocrvqa_question(
    anns: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Ground a ViOCRVQA cover query (Author/Publisher/Translator) using its own GT title.

    Uses only the official ground-truth title annotation of the exact same book image
    so the query is unambiguously retrievable across a multi-document corpus while
    preserving the original ground-truth answer verbatim.
    """
    title_ans: str | None = None
    for a in anns:
        if _is_viocrvqa_title_q(a["question"]):
            cand = " ".join(a["answer"].strip().split())
            if len(cand) >= 6:
                title_ans = cand
                break
    if not title_ans:
        return None

    # Prefer printed cover metadata (Author / Publisher / Translator) over Genre,
    # and prevent answer leakage when the answer string appears inside the book title.
    candidates = [
        a
        for a in anns
        if not _is_viocrvqa_title_q(a["question"])
        and not _is_viocrvqa_genre_q(a["question"])
        and a["answer"].strip().lower() not in title_ans.lower()
    ]
    if not candidates:
        return None

    chosen = candidates[0]
    orig_q = " ".join(chosen["question"].strip().split())
    replacement = f'cuốn sách "{title_ans}"'
    if VIOCRVQA_DEICTIC_RE.search(orig_q):
        grounded_q = VIOCRVQA_DEICTIC_RE.sub(replacement, orig_q, count=1)
    else:
        grounded_q = f'Đối với {replacement}, {orig_q}'
    if not grounded_q.endswith("?"):
        grounded_q = f"{grounded_q}?"

    return {
        "question": grounded_q,
        "original_question": orig_q,
        "book_title": title_ans,
        "decontextualized": True,
        "answer": chosen["answer"],
    }


def is_retrievable_vitextvqa(question: str, answer: str) -> bool:
    q = " ".join(question.strip().split())
    ql = q.lower()
    if len(q) < 28 or len(answer.strip()) < 2:
        return False
    if any(b in ql for b in VITEXTVQA_BANNED_SUBSTRINGS):
        return False
    return bool(VITEXTVQA_ENTITY_RE.search(q))


def is_retrievable_infographic(question: str) -> bool:
    q = " ".join(question.strip().lower().split())
    if len(q) < 40:
        return False
    return not any(q.startswith(p) for p in GENERIC_INFOGRAPHIC_PREFIXES)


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

    # Prepare retrievable queries per image
    best_query_by_img: dict[int, dict[str, Any]] = {}
    used_titles: set[str] = set()

    img_ids_all = list(by_img.keys())
    rng.shuffle(img_ids_all)

    for iid in img_ids_all:
        anns = by_img[iid]
        if name == "viocrvqa":
            decon = decontextualize_viocrvqa_question(anns)
            if decon is not None:
                t_norm = decon["book_title"].lower()
                if t_norm not in used_titles:
                    used_titles.add(t_norm)
                    best_query_by_img[iid] = decon
        elif name == "vitextvqa":
            retrievable = [
                a for a in anns if is_retrievable_vitextvqa(a["question"], a["answer"])
            ]
            if retrievable:
                best_query_by_img[iid] = {
                    "question": " ".join(retrievable[0]["question"].strip().split()),
                    "answer": retrievable[0]["answer"],
                    "decontextualized": False,
                }
        else:
            best_query_by_img[iid] = {
                "question": " ".join(anns[0]["question"].strip().split()),
                "answer": anns[0]["answer"],
                "decontextualized": False,
            }

    # Prioritize images that have a verified retrievable query
    good_img_ids = [iid for iid in img_ids_all if iid in best_query_by_img]
    other_img_ids = [iid for iid in img_ids_all if iid not in best_query_by_img]

    selected_ids = (good_img_ids + other_img_ids)[:max_images]
    out_dir = out_clean_dir / name
    if out_dir.exists():
        for old_img in out_dir.glob("*.png"):
            old_img.unlink()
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

            if len(qa_rows) < max_queries and iid in best_query_by_img:
                chosen = best_query_by_img[iid]
                qa_entry: dict[str, Any] = {
                    "qid": f"{name}_{len(qa_rows) + 1:03d}",
                    "source_dataset": name,
                    "domain": domain,
                    "language": "vi",
                    "question": chosen["question"],
                    "answer": chosen["answer"],
                    "evidence_images": [image_key],
                    "decontextualized": bool(chosen.get("decontextualized", False)),
                }
                if chosen.get("original_question"):
                    qa_entry["original_question"] = chosen["original_question"]
                qa_rows.append(qa_entry)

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

    # Prefer already-cached images among shuffled test split to keep build fast & reproducible
    cached_names = {p.name for p in cache_images_dir.glob("*")} if cache_images_dir.exists() else set()
    img_paths = list(by_img.keys())
    rng.shuffle(img_paths)
    cached_paths = [p for p in img_paths if Path(p).name in cached_names]
    uncached_paths = [p for p in img_paths if Path(p).name not in cached_names]
    selected_paths = (cached_paths + uncached_paths)[:max_images]

    cache_images_dir.mkdir(parents=True, exist_ok=True)
    out_dir = out_clean_dir / "viinfographicvqa"
    if out_dir.exists():
        for old_img in out_dir.glob("*.png"):
            old_img.unlink()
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

        anns_img = by_img[rel_path]
        retrievable = [a for a in anns_img if is_retrievable_infographic(str(a["question"]))]
        chosen = retrievable[0] if retrievable else anns_img[0]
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

        if len(qa_rows) < max_queries and retrievable:
            qa_rows.append(
                {
                    "qid": f"viinfo_{len(qa_rows) + 1:03d}",
                    "source_dataset": "viinfographicvqa",
                    "domain": f"infographic:{element}",
                    "language": "vi",
                    "question": " ".join(str(chosen["question"]).strip().split()),
                    "answer": str(chosen["answer"]).strip(),
                    "evidence_images": [image_key],
                    "decontextualized": False,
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
    if out_dir.exists():
        for old_img in out_dir.glob("*.png"):
            old_img.unlink()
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
                    "decontextualized": False,
                }
            )

    return corpus_rows, qa_rows


def build_all(cfg: dict[str, Any], skip_viinfo_download: bool = False) -> None:
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)

    pages_dir = Path(cfg["paths"]["pages_dir"])
    clean_dir = pages_dir / "clean"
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
