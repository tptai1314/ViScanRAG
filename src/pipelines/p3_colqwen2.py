"""Pipeline P3: OCR-Free Visual Retrieval (ColQwen2.5-v0.2 / ColQwen2, 4-bit NF4 on T4).

Features:
  - Supports `vidore/colqwen2.5-v0.2` (Qwen2.5-VL-3B backbone, dynamic resolution)
    with graceful fallback to `ColQwen2` for legacy checkpoints
  - Auto-selects `torch.bfloat16` on supported GPUs (e.g., RTX 12GB), falling back to `float16`
  - Searches strictly within each dataset pool (up to 300 imgs per domain in Package B)
  - Built-in `--quant-audit-n 100` mode comparing FP16 vs. 4-bit NF4 retrieval rankings
    (NDCG@5 delta + mean Spearman rank correlation) to verify quantization fidelity

Usage:
    python -m src.pipelines.p3_colqwen2 --config configs/experiment.yaml --levels clean mild severe
    python -m src.pipelines.p3_colqwen2 --config configs/experiment.yaml --quant-audit-n 100
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm

from src.pipelines.common import (
    evaluate_ranking_records,
    load_config,
    load_corpus,
    load_qa,
    resolve_image_path,
    save_rankings,
)


def load_colqwen25_processor(model_name: str) -> Any:
    """Load ColQwen2.5 processor safely with transformers>=4.57 (bypasses NoneType jinja bug)."""
    from colpali_engine.models import ColQwen2_5_Processor
    from huggingface_hub import snapshot_download

    try:
        return ColQwen2_5_Processor.from_pretrained(model_name)
    except TypeError:
        local_dir = snapshot_download(
            model_name, ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.jinja"]
        )
        return ColQwen2_5_Processor.from_pretrained(local_dir)


def load_colqwen(model_name: str, load_in_4bit: bool = True) -> tuple[Any, Any]:
    import torch
    from transformers import BitsAndBytesConfig

    is_v25 = "2.5" in model_name or "2_5" in model_name
    if is_v25:
        from colpali_engine.models import ColQwen2_5 as ModelCls
    else:
        from colpali_engine.models import ColQwen2 as ModelCls
        from colpali_engine.models import ColQwen2Processor as ProcCls

    compute_dtype = torch.float32
    if torch.cuda.is_available():
        compute_dtype = (
            torch.bfloat16
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
            else torch.float16
        )

    quant_cfg = None
    if load_in_4bit and torch.cuda.is_available():
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = ModelCls.from_pretrained(
        model_name,
        torch_dtype=compute_dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        quantization_config=quant_cfg,
    ).eval()
    processor = load_colqwen25_processor(model_name) if is_v25 else ProcCls.from_pretrained(model_name)
    return model, processor


def encode_documents(
    model: Any,
    processor: Any,
    corpus_rows: list[dict[str, Any]],
    pages_dir: Path,
    level: str,
    cache_file: Path | None,
    batch_size: int = 2,
) -> tuple[list[str], list[Any], dict[str, float]]:
    import torch

    if cache_file and cache_file.exists():
        payload = torch.load(cache_file, map_location="cpu", weights_only=False)
        return payload["image_ids"], payload["embeddings"], payload["timing"]

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    image_ids: list[str] = [row["image_id"] for row in corpus_rows]
    embs_by_id: dict[str, Any] = {}

    # Sort by actual on-disk pixel area for this degradation level so batched images have nearly identical patch counts
    # and never exceed 8 GB GDDR6 (prevents Windows WDDM shared-RAM paging on giant pages).
    row_areas: dict[str, int] = {}
    for r in corpus_rows:
        p = resolve_image_path(r, pages_dir, level)
        try:
            with Image.open(p) as im:
                w, h = im.size
            row_areas[r["image_id"]] = int(w) * int(h)
        except Exception:
            row_areas[r["image_id"]] = int(r.get("width") or 0) * int(r.get("height") or 0)

    indexed_rows = sorted(
        corpus_rows,
        key=lambda r: row_areas.get(r["image_id"], 0),
    )

    def _encode_one(row: dict[str, Any]) -> Any:
        img_path = resolve_image_path(row, pages_dir, level)
        with Image.open(img_path) as im:
            pil = im.convert("RGB")
        inp = processor.process_images([pil]).to(model.device)
        with torch.inference_mode():
            out = model(**inp)[0]
        attn = inp.get("attention_mask")
        if attn is not None:
            out = out[attn[0].bool()]
        res = out.to(dtype=torch.float16, device="cpu")
        del inp, out
        return res

    t0 = time.perf_counter()
    bs = max(1, int(batch_size))
    # Adaptive batching calibrated strictly inside 8 GB GDDR6 (prevents Windows WDDM shared-RAM paging):
    # ColQwen2.5 4-bit uses ~3.65 GB base; bs=3 for small <=250k px pages, bs=2 for <=850k px, bs=1 for larger pages.
    from concurrent.futures import ThreadPoolExecutor

    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_cap = 1
    for row in indexed_rows:
        area = row_areas.get(row["image_id"], 0)
        if bs <= 1 or area <= 0 or area > 1_000_000:
            cap = 1
        elif area <= 200_000:
            cap = max(bs, 5)
        elif area <= 350_000:
            cap = max(bs, 4)
        elif area <= 600_000:
            cap = max(bs, 3)
        else:
            cap = max(bs, 2)
        if cap == 1:
            if cur:
                batches.append(cur)
                cur = []
            batches.append([row])
        else:
            if cur and (len(cur) >= min(cur_cap, cap)):
                batches.append(cur)
                cur = []
            if not cur:
                cur_cap = cap
            cur.append(row)
            if len(cur) >= cur_cap:
                batches.append(cur)
                cur = []
    if cur:
        batches.append(cur)

    def _load_batch_pils(b_rows: list[dict[str, Any]]) -> list[Image.Image]:
        imgs: list[Image.Image] = []
        for row in b_rows:
            img_path = resolve_image_path(row, pages_dir, level)
            with Image.open(img_path) as im:
                imgs.append(im.convert("RGB"))
        return imgs

    def _encode_pils_recursive(b_rows: list[dict[str, Any]], b_pils: list[Image.Image]) -> None:
        if len(b_rows) == 1:
            inp = processor.process_images([b_pils[0]]).to(model.device)
            with torch.inference_mode():
                out = model(**inp)[0]
            attn = inp.get("attention_mask")
            if attn is not None:
                out = out[attn[0].bool()]
            embs_by_id[b_rows[0]["image_id"]] = out.to(dtype=torch.float16, device="cpu")
            del inp, out
            return
        try:
            inputs = processor.process_images(b_pils).to(model.device)
            with torch.inference_mode():
                out = model(**inputs)
            attn_mask = inputs.get("attention_mask")
            for j, (row, vec) in enumerate(zip(b_rows, out)):
                if attn_mask is not None:
                    vec = vec[attn_mask[j].bool()]
                embs_by_id[row["image_id"]] = vec.to(dtype=torch.float16, device="cpu")
            del inputs, out
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
                mid = len(b_rows) // 2
                _encode_pils_recursive(b_rows[:mid], b_pils[:mid])
                _encode_pils_recursive(b_rows[mid:], b_pils[mid:])
            else:
                raise

    step_num = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        prefetch_futs = {}
        prefetch_ahead = 4
        for idx_p in range(min(prefetch_ahead, len(batches))):
            prefetch_futs[idx_p] = pool.submit(_load_batch_pils, batches[idx_p])

        for b_idx, batch_rows in enumerate(tqdm(batches, desc=f"P3 ColQwen encode [{level}]")):
            nxt = b_idx + prefetch_ahead
            if nxt < len(batches):
                prefetch_futs[nxt] = pool.submit(_load_batch_pils, batches[nxt])
            pil_imgs = prefetch_futs.pop(b_idx).result()
            _encode_pils_recursive(batch_rows, pil_imgs)

            step_num += 1
            if torch.cuda.is_available() and (step_num % 24 == 0):
                torch.cuda.empty_cache()

    doc_embs: list[Any] = [embs_by_id[iid] for iid in image_ids]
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
    if cache_file:
        torch.save(
            {"image_ids": image_ids, "embeddings": doc_embs, "timing": timing},
            cache_file,
        )
    return image_ids, doc_embs, timing


def retrieve_colqwen(
    model: Any,
    processor: Any,
    corpus_rows: list[dict[str, Any]],
    image_ids: list[str],
    doc_embs: list[Any],
    qa_rows: list[dict[str, Any]],
    query_batch_size: int = 8,
    top_k: int = 20,
    within_dataset: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    import torch

    id_to_idx = {iid: idx for idx, iid in enumerate(image_ids)}
    ds_to_ids: dict[str, list[str]] = defaultdict(list)
    for row in corpus_rows:
        if row["image_id"] in id_to_idx:
            ds_to_ids[row["source_dataset"]].append(row["image_id"])

    t0 = time.perf_counter()
    query_embs: list[Any] = []
    questions = [q["question"] for q in qa_rows]
    for start in tqdm(
        range(0, len(questions), query_batch_size), desc="P3 ColQwen queries"
    ):
        batch_q = questions[start : start + query_batch_size]
        q_in = processor.process_queries(batch_q).to(model.device)
        with torch.no_grad():
            q_out = model(**q_in)
        for vec in q_out:
            query_embs.append(vec.to(dtype=torch.float16, device="cpu"))
        del q_in, q_out

    ranking_records: list[dict[str, Any]] = []
    if within_dataset:
        q_by_ds: dict[str, list[int]] = defaultdict(list)
        for qi, q in enumerate(qa_rows):
            q_by_ds[q["source_dataset"]].append(qi)

        scores_by_qidx: dict[int, list[tuple[str, float]]] = {}
        for ds, q_idxs in q_by_ds.items():
            cand_ids = ds_to_ids[ds]
            cand_embs = [doc_embs[id_to_idx[iid]] for iid in cand_ids]
            sub_q_embs = [query_embs[qi] for qi in q_idxs]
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
                    "split": q.get("split", "test"),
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
                    "split": q.get("split", "test"),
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


def run_quantization_audit(
    cfg: dict[str, Any],
    corpus_rows: list[dict[str, Any]],
    qa_rows: list[dict[str, Any]],
    n_images: int = 100,
) -> dict[str, Any]:
    """Compare FP16 vs. 4-bit NF4 on a 100-image subset to validate quantization fidelity."""
    import torch

    pages_dir = Path(cfg["paths"]["pages_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    model_name = cfg["retrieval"]["colqwen_model"]

    sub_corpus = [r for r in corpus_rows if r["language"] == "vi"][:n_images]
    sub_ids = {r["image_id"] for r in sub_corpus}
    sub_qa = [q for q in qa_rows if any(e in sub_ids for e in q["evidence_images"])]

    results_by_mode: dict[str, list[dict[str, Any]]] = {}
    vram_by_mode: dict[str, float] = {}

    for mode, use_4bit in (("fp16", False), ("nf4_4bit", True)):
        model, proc = load_colqwen(model_name, load_in_4bit=use_4bit)
        img_ids, embs, t_idx = encode_documents(
            model, proc, sub_corpus, pages_dir, "clean", cache_file=None, batch_size=1
        )
        recs, _ = retrieve_colqwen(
            model, proc, sub_corpus, img_ids, embs, sub_qa, top_k=len(sub_corpus), within_dataset=False
        )
        results_by_mode[mode] = recs
        vram_by_mode[mode] = t_idx["peak_vram_mb"]
        del model, proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ev_fp16 = evaluate_ranking_records(results_by_mode["fp16"])["all"]
    ev_4bit = evaluate_ranking_records(results_by_mode["nf4_4bit"])["all"]

    # Rank correlation across queries
    fp16_by_q = {r["qid"]: {it["image_id"]: it["score"] for it in r["results"]} for r in results_by_mode["fp16"]}
    nf4_by_q = {r["qid"]: {it["image_id"]: it["score"] for it in r["results"]} for r in results_by_mode["nf4_4bit"]}
    rhos = []
    for qid in fp16_by_q:
        common = sorted(set(fp16_by_q[qid]) & set(nf4_by_q[qid]))
        if len(common) >= 5:
            rho, _ = spearmanr([fp16_by_q[qid][i] for i in common], [nf4_by_q[qid][i] for i in common])
            rhos.append(float(rho))

    report = {
        "model": model_name,
        "num_images": len(sub_corpus),
        "num_queries": len(sub_qa),
        "fp16_metrics": ev_fp16,
        "nf4_4bit_metrics": ev_4bit,
        "ndcg5_abs_diff": round(abs(ev_fp16["ndcg@5"] - ev_4bit["ndcg@5"]), 4),
        "mean_score_spearman_rho": round(sum(rhos) / max(1, len(rhos)), 4),
        "vram_mb": vram_by_mode,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "p3_quantization_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Quantization audit saved -> {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pipeline P3 (ColQwen2.5-v0.2 4-bit).")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Image encoding batch size (defaults to config colqwen_batch_size, 1 on 12GB VRAM).",
    )
    parser.add_argument("--query-batch-size", type=int, default=8)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--quant-audit-n",
        type=int,
        default=0,
        help="If >0, run FP16 vs 4-bit NF4 fidelity audit on N clean Vietnamese images.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    pages_dir = Path(cfg["paths"]["pages_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"])

    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])

    if args.quant_audit_n > 0:
        run_quantization_audit(cfg, corpus_rows, qa_rows, n_images=args.quant_audit_n)
        return

    active_corpus = corpus_rows[: args.limit] if args.limit else corpus_rows
    active_ids = {r["image_id"] for r in active_corpus}
    active_qa = [
        q for q in qa_rows if any(e in active_ids for e in q["evidence_images"])
    ]

    model_name = cfg["retrieval"]["colqwen_model"]
    batch_size = args.batch_size or int(cfg["retrieval"].get("colqwen_batch_size", 1))
    use_4bit = (
        bool(cfg["retrieval"].get("colqwen_load_in_4bit", True)) and not args.no_4bit
    )
    model, processor = load_colqwen(model_name, load_in_4bit=use_4bit)

    for level in args.levels:
        emb_cache = cache_dir / "colqwen25_p3" / f"{level}_doc_embs.pt"
        img_ids, doc_embs, idx_timing = encode_documents(
            model=model,
            processor=processor,
            corpus_rows=active_corpus,
            pages_dir=pages_dir,
            level=level,
            cache_file=emb_cache,
            batch_size=batch_size,
        )
        records, q_timing = retrieve_colqwen(
            model=model,
            processor=processor,
            corpus_rows=active_corpus,
            image_ids=img_ids,
            doc_embs=doc_embs,
            qa_rows=active_qa,
            query_batch_size=args.query_batch_size,
            top_k=20,
            within_dataset=True,
        )
        rank_path = cache_dir / f"rankings_p3_{level}.jsonl"
        save_rankings(records, rank_path)

        metrics = evaluate_ranking_records(records, split="test")
        meta = {
            "pipeline": "p3_colqwen25",
            "level": level,
            "model": model_name,
            "load_in_4bit": use_4bit,
            "index_timing": idx_timing,
            "query_timing": q_timing,
            "metrics_test": metrics,
        }
        (cache_dir / f"metrics_p3_{level}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[P3 Retrieval {level}] -> {rank_path}")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
