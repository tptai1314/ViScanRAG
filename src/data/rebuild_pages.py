"""Reconstruct exact 1,092 benchmark pages (`data/pages/{clean,mild,severe}/`) from `benchmark_corpus.csv`.

Never modifies `data/annotations/benchmark_corpus.csv` or `benchmark_qa.jsonl`.
Downloads missing public archives into `data/external/` (which are also reused by
`src/semi_supervised/build_unlabeled_pool.py` for train-split unlabeled sampling),
extracts the exact 1,092 clean PNGs matching `benchmark_corpus.csv`, and runs
deterministic `degrade.py --seeds 42` to generate all 3,276 images (Clean/Mild/Severe).

Usage:
    python -m src.data.rebuild_pages --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

from src.data.degrade import load_config, run_degradation
from src.data.download_external import ARCHIVES, download_stream


def _load_manifest_by_dataset(corpus_csv: Path) -> dict[str, list[dict[str, str]]]:
    by_ds: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(corpus_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_ds[r["source_dataset"]].append(r)
    return by_ds


def _rebuild_vidore_infovqa(rows: list[dict[str, str]]) -> int:
    missing = [r for r in rows if not Path(r["clean_image"]).exists()]
    if not missing:
        print(f"[SKIP] vidore_infovqa_en: all {len(rows)} clean pages exist.")
        return len(rows)

    url, parquet_path = ARCHIVES["vidore_infovqa"]
    if not parquet_path.exists() or parquet_path.stat().st_size == 0:
        print(f"[INFO] Downloading vidore_infovqa -> {parquet_path}")
        download_stream(url, parquet_path)

    df = pd.read_parquet(parquet_path)
    saved = len(rows) - len(missing)
    for r in tqdm(missing, desc="Rebuild vidore_infovqa_en"):
        # image_id format: vidore_infovqa_{idx:04d}_{stem[:24]}
        parts = r["image_id"].split("_")
        idx = int(parts[2])
        img_field = df.iloc[idx]["image"]
        if isinstance(img_field, dict) and img_field.get("bytes"):
            im = Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
        elif isinstance(img_field, (bytes, bytearray)):
            im = Image.open(io.BytesIO(img_field)).convert("RGB")
        else:
            im = Image.open(img_field).convert("RGB")
        out_p = Path(r["clean_image"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_p, format="PNG")
        saved += 1
    return saved


def _rebuild_viinfographicvqa(rows: list[dict[str, str]]) -> int:
    missing = [r for r in rows if not Path(r["clean_image"]).exists()]
    if not missing:
        print(f"[SKIP] viinfographicvqa: all {len(rows)} clean pages exist.")
        return len(rows)

    repo = "duytranus/ViInfographicVQA"
    test_json = hf_hub_download(repo, "data/single_test.json", repo_type="dataset")
    data = json.loads(Path(test_json).read_text(encoding="utf-8"))
    stem_to_rel: dict[str, str] = {}
    for item in data:
        if isinstance(item, dict) and item.get("image_path"):
            rel = str(item["image_path"]).replace("\\", "/")
            stem_to_rel[Path(rel).stem] = rel

    saved = len(rows) - len(missing)
    for r in tqdm(missing, desc="Rebuild viinfographicvqa"):
        stem = r["image_id"].replace("viinfographicvqa_", "", 1)
        rel = stem_to_rel.get(stem, f"images/{stem}.jpg")
        local_fp = hf_hub_download(repo, rel, repo_type="dataset")
        with Image.open(local_fp) as im:
            rgb = im.convert("RGB")
            out_p = Path(r["clean_image"])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(out_p, format="PNG")
        saved += 1
    return saved


def _rebuild_uit_zip_dataset(ds_key: str, rows: list[dict[str, str]]) -> int:
    missing = [r for r in rows if not Path(r["clean_image"]).exists()]
    if not missing:
        print(f"[SKIP] {ds_key}: all {len(rows)} clean pages exist.")
        return len(rows)

    repo = "nhonhoccode/ViOCRVQA" if ds_key == "viocrvqa" else "nhonhoccode/ViTextVQA"
    url, zip_path = ARCHIVES[ds_key]
    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        print(f"[WARN] Removing corrupted/incomplete archive: {zip_path}")
        zip_path.unlink()
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        print(f"[INFO] Downloading {ds_key} archive -> {zip_path}")
        download_stream(url, zip_path)

    test_json_fp = hf_hub_download(repo, "test.json", repo_type="dataset")
    raw = json.loads(Path(test_json_fp).read_text(encoding="utf-8"))

    id_to_fname: dict[str, str] = {}
    if isinstance(raw, dict) and "images" in raw:
        for item in raw["images"]:
            if isinstance(item, dict) and "id" in item and item.get("filename"):
                id_to_fname[str(item["id"])] = Path(str(item["filename"])).name
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                iid = item.get("id") or item.get("image_id")
                fn = item.get("filename") or item.get("image_name") or item.get("image")
                if iid is not None and fn:
                    id_to_fname[str(iid)] = Path(str(fn)).name

    prefix = f"{ds_key}_"
    wanted_by_basename: dict[str, Path] = {}
    wanted_by_stem: dict[str, Path] = {}
    for r in missing:
        orig_id = r["image_id"][len(prefix) :]
        out_p = Path(r["clean_image"])
        fname = id_to_fname.get(orig_id)
        if fname:
            wanted_by_basename[fname] = out_p
            wanted_by_stem[Path(fname).stem] = out_p
        wanted_by_stem[orig_id] = out_p

    saved = len(rows) - len(missing)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in tqdm(zf.namelist(), desc=f"Extract {ds_key} clean pages"):
            if not member.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            bname = Path(member).name
            stem = Path(member).stem
            out_p = wanted_by_basename.get(bname) or wanted_by_stem.get(stem)
            if out_p is None or out_p.exists():
                continue
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as fp:
                im = Image.open(io.BytesIO(fp.read())).convert("RGB")
                im.save(out_p, format="PNG")
            saved += 1
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild exact 1,092 benchmark pages & seed=42 degradations.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--skip-degrade", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    corpus_csv = Path(cfg["paths"]["corpus_file"])
    by_ds = _load_manifest_by_dataset(corpus_csv)

    counts = {}
    if "vidore_infovqa_en" in by_ds:
        counts["vidore_infovqa_en"] = _rebuild_vidore_infovqa(by_ds["vidore_infovqa_en"])
    if "viinfographicvqa" in by_ds:
        counts["viinfographicvqa"] = _rebuild_viinfographicvqa(by_ds["viinfographicvqa"])
    if "viocrvqa" in by_ds:
        counts["viocrvqa"] = _rebuild_uit_zip_dataset("viocrvqa", by_ds["viocrvqa"])
    if "vitextvqa" in by_ds:
        counts["vitextvqa"] = _rebuild_uit_zip_dataset("vitextvqa", by_ds["vitextvqa"])

    print("[SUMMARY] Clean pages reconstructed:", counts)
    total_expected = sum(len(v) for v in by_ds.values())
    total_present = sum(
        1 for rows in by_ds.values() for r in rows if Path(r["clean_image"]).exists()
    )
    print(f"[CHECK] Clean pages present: {total_present}/{total_expected}")
    if total_present < total_expected:
        raise RuntimeError(f"Missing {total_expected - total_present} clean pages!")

    if not args.skip_degrade:
        run_degradation(cfg, seeds=[int(cfg.get("seed", 42))])


if __name__ == "__main__":
    main()
