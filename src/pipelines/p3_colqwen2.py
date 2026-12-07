"""Pipeline P3: OCR-Free Visual Retrieval (ColQwen2 4-bit on GPU T4 16GB).

Features:
  - Loads `vidore/colqwen2-v1.0` with 4-bit NF4 quantization (`bitsandbytes`) for 16GB T4
  - Encodes document page images in small batches and caches multi-vector embeddings
    to `artifacts_cache/colqwen2_p3/{level}_doc_embs.pt`
  - Computes MaxSim scores (`processor.score_multi_vector`) within each language pool
  - Logs peak GPU VRAM (MB), indexing time (s/image), and query latency (ms/query)

Usage:
    python -m src.pipelines.p3_colqwen2 --config configs/experiment.yaml --levels clean mild severe
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

from src.pipelines.common import (
    evaluate_ranking_records,
    load_config,
    load_corpus,
    load_qa,
    resolve_image_path,
    save_rankings,
)


def load_colqwen2(model_name: str, load_in_4bit: bool = True) -> tuple[Any, Any]:
    import torch
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    from transformers import BitsAndBytesConfig

    quant_cfg = None
    if load_in_4bit and torch.cuda.is_available():
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = ColQwen2.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        quantization_config=quant_cfg,
    ).eval()
    processor = ColQwen2Processor.from_pretrained(model_name)
    return model, processor


def encode_documents(
    model: Any,
    processor: Any,
    corpus_rows: list[dict[str, Any]],
    pages_dir: Path,
    level: str,
    cache_file: Path,
    batch_size: int = 2,
) -> tuple[list[str], list[Any], dict[str, float]]:
    import torch

    if cache_file.exists():
        payload = torch.load(cache_file, map_location="cpu", weights_only=False)
        return payload["image_ids"], payload["embeddings"], payload["timing"]

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    image_ids: list[str] = []
    doc_embs: list[Any] = []
    t0 = time.perf_counter()

    for start in tqdm(
        range(0, len(corpus_rows), batch_size), desc=f"P3 ColQwen2 encode [{level}]"
    ):
        batch_rows = corpus_rows[start : start + batch_size]
        pil_imgs = []
        for row in batch_rows:
            img_path = resolve_image_path(row, pages_dir, level)
            with Image.open(img_path) as im:
                pil_imgs.append(im.convert("RGB"))
            image_ids.append(row["image_id"])

        inputs = processor.process_images(pil_imgs).to(model.device)
        with torch.no_grad():
            out = model(**inputs)
        for vec in out:
            doc_embs.append(vec.to(dtype=torch.float16, device="cpu"))

        del inputs, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    timing = {
        "index_total_sec": round(elapsed, 3),
        "index_sec_per_image": round(elapsed / max(1, len(corpus_rows)), 4),
        "peak_vram_mb": peak_vram_mb,
    }
    torch.save(
        {"image_ids": image_ids, "embeddings": doc_embs, "timing": timing},
        cache_file,
    )
    return image_ids, doc_embs, timing


def retrieve_colqwen2(
    model: Any,
    processor: Any,
    corpus_rows: list[dict[str, Any]],
    image_ids: list[str],
    doc_embs: list[Any],
    qa_rows: list[dict[str, Any]],
    query_batch_size: int = 8,
    top_k: int = 20,
    within_language: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    import torch

    id_to_idx = {iid: idx for idx, iid in enumerate(image_ids)}
    lang_to_ids: dict[str, list[str]] = defaultdict(list)
    for row in corpus_rows:
        if row["image_id"] in id_to_idx:
            lang_to_ids[row["language"]].append(row["image_id"])

    t0 = time.perf_counter()
    query_embs: list[Any] = []
    questions = [q["question"] for q in qa_rows]
    for start in tqdm(
        range(0, len(questions), query_batch_size), desc="P3 ColQwen2 queries"
    ):
        batch_q = questions[start : start + query_batch_size]
        q_in = processor.process_queries(batch_q).to(model.device)
        with torch.no_grad():
            q_out = model(**q_in)
        for vec in q_out:
            query_embs.append(vec.to(dtype=torch.float16, device="cpu"))
        del q_in, q_out

    # Score within each language group using MaxSim
    ranking_records: list[dict[str, Any]] = []
    if within_language:
        q_by_lang: dict[str, list[int]] = defaultdict(list)
        for qi, q in enumerate(qa_rows):
            q_by_lang[q["language"]].append(qi)

        scores_by_qidx: dict[int, list[tuple[str, float]]] = {}
        for lang, q_idxs in q_by_lang.items():
            cand_ids = lang_to_ids[lang]
            cand_embs = [doc_embs[id_to_idx[iid]] for iid in cand_ids]
            sub_q_embs = [query_embs[qi] for qi in q_idxs]
            # Shape: (len(sub_q_embs), len(cand_embs))
            score_mat = processor.score_multi_vector(sub_q_embs, cand_embs)
            for local_i, qi in enumerate(q_idxs):
                row_scores = score_mat[local_i].tolist()
                paired = sorted(
                    zip(cand_ids, row_scores), key=lambda x: x[1], reverse=True
                )
                scores_by_qidx[qi] = paired[:top_k]

        for qi, q in enumerate(qa_rows):
            top_results = [
                {"image_id": iid, "score": round(float(sc), 6), "rank": rank}
                for rank, (iid, sc) in enumerate(scores_by_qidx[qi], start=1)
            ]
            ranking_records.append(
                {
                    "qid": q["qid"],
                    "source_dataset": q["source_dataset"],
                    "language": q["language"],
                    "evidence_images": q["evidence_images"],
                    "results": top_results,
                }
            )
    else:
        score_mat = processor.score_multi_vector(query_embs, doc_embs)
        for qi, q in enumerate(qa_rows):
            row_scores = score_mat[qi].tolist()
            paired = sorted(
                zip(image_ids, row_scores), key=lambda x: x[1], reverse=True
            )[:top_k]
            top_results = [
                {"image_id": iid, "score": round(float(sc), 6), "rank": rank}
                for rank, (iid, sc) in enumerate(paired, start=1)
            ]
            ranking_records.append(
                {
                    "qid": q["qid"],
                    "source_dataset": q["source_dataset"],
                    "language": q["language"],
                    "evidence_images": q["evidence_images"],
                    "results": top_results,
                }
            )

    query_sec = time.perf_counter() - t0
    timing = {
        "query_total_sec": round(query_sec, 3),
        "query_latency_ms": round((query_sec / max(1, len(qa_rows))) * 1000.0, 2),
    }
    return ranking_records, timing


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pipeline P3 (ColQwen2 4-bit).")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--query-batch-size", type=int, default=8)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pages_dir = Path(cfg["paths"]["pages_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"])

    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])
    active_corpus = corpus_rows[: args.limit] if args.limit else corpus_rows
    active_ids = {r["image_id"] for r in active_corpus}
    active_qa = [
        q for q in qa_rows if any(e in active_ids for e in q["evidence_images"])
    ]

    model_name = cfg["retrieval"]["colqwen_model"]
    use_4bit = bool(cfg["retrieval"].get("colqwen_load_in_4bit", True)) and not args.no_4bit
    model, processor = load_colqwen2(model_name, load_in_4bit=use_4bit)

    for level in args.levels:
        emb_cache = cache_dir / "colqwen2_p3" / f"{level}_doc_embs.pt"
        img_ids, doc_embs, idx_timing = encode_documents(
            model=model,
            processor=processor,
            corpus_rows=active_corpus,
            pages_dir=pages_dir,
            level=level,
            cache_file=emb_cache,
            batch_size=args.batch_size,
        )
        records, q_timing = retrieve_colqwen2(
            model=model,
            processor=processor,
            corpus_rows=active_corpus,
            image_ids=img_ids,
            doc_embs=doc_embs,
            qa_rows=active_qa,
            query_batch_size=args.query_batch_size,
            top_k=20,
            within_language=True,
        )
        rank_path = cache_dir / f"rankings_p3_{level}.jsonl"
        save_rankings(records, rank_path)

        metrics = evaluate_ranking_records(records)
        meta = {
            "pipeline": "p3_colqwen2",
            "level": level,
            "model": model_name,
            "load_in_4bit": use_4bit,
            "index_timing": idx_timing,
            "query_timing": q_timing,
            "metrics": metrics,
        }
        (cache_dir / f"metrics_p3_{level}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[P3 Retrieval {level}] -> {rank_path}")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
