"""Evaluate Semi-Supervised QLoRA-Adapted ColQwen2.5 on ViScanRAG Held-Out Test Split.

Loads 4-bit NF4 base `vidore/colqwen2.5-v0.2` + saved PEFT LoRA adapter, evaluates
within-dataset retrieval across Clean/Mild/Severe (strictly `split == "test"`),
computes 95% bootstrap CIs, and runs paired bootstrap significance tests against
zero-shot P3 when cached P3 rankings are available.

Usage:
    python -m src.semi_supervised.eval_adapted_colqwen --adapter artifacts_cache/semi_sup/checkpoints/colqwen25_full_u1000_s42 --tag p3_semisup_full
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path
from typing import Any

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import torch

from src.eval.analyze_results import bootstrap_ci95
from src.eval.retrieval_metrics import ndcg_at_k, paired_bootstrap_pvalue, recall_at_k
from src.pipelines.common import (
    evaluate_ranking_records,
    load_config,
    load_corpus,
    load_qa,
    load_rankings,
    save_rankings,
)
from src.pipelines.p3_colqwen2 import encode_documents, load_colqwen, load_colqwen25_processor, retrieve_colqwen


def load_adapted_colqwen(base_model_name: str, adapter_dir: Path | None, load_in_4bit: bool = True) -> tuple[Any, Any]:
    if adapter_dir is not None and adapter_dir.exists():
        # Saved adapter_config.json references vidore/colqwen2.5-base directly;
        # load via ColQwen2_5.from_pretrained(adapter_dir) with base processor.
        import torch
        from colpali_engine.models import ColQwen2_5
        from transformers import BitsAndBytesConfig

        use_cuda = torch.cuda.is_available()
        compute_dtype = (
            torch.bfloat16
            if (use_cuda and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            else (torch.float16 if use_cuda else torch.float32)
        )
        quant_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            if (load_in_4bit and use_cuda)
            else None
        )
        model = ColQwen2_5.from_pretrained(
            str(adapter_dir),
            torch_dtype=compute_dtype,
            device_map="auto" if use_cuda else "cpu",
            quantization_config=quant_cfg,
        ).eval()
        processor = load_colqwen25_processor(base_model_name)
        print(f"[INFO] Loaded adapted ColQwen2.5 QLoRA checkpoint from {adapter_dir}")
        return model, processor

    model, processor = load_colqwen(base_model_name, load_in_4bit=load_in_4bit)
    print("[INFO] Evaluating zero-shot base ColQwen2.5 (no adapter).")
    return model, processor


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate QLoRA-adapted ColQwen2.5 on ViScanRAG Held-Out Test.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--adapter", default="none", help="Path to saved PEFT adapter dir, or 'none' for zero-shot.")
    parser.add_argument("--tag", default="p3_semisup")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--query-batch-size", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true", help="Re-encode doc embeddings instead of loading stale cache.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])
    top_k = int(cfg["retrieval"].get("top_k", 20))
    model_name = cfg["retrieval"]["colqwen_model"]

    adapter_path = None if args.adapter.lower() == "none" else Path(args.adapter)
    model, processor = load_adapted_colqwen(model_name, adapter_path, load_in_4bit=True)

    summary_rows: list[dict[str, Any]] = []
    for level in args.levels:
        emb_cache = cache_dir / f"{args.tag}_doc_embs_{level}.pt"
        if args.overwrite and emb_cache.exists():
            emb_cache.unlink()
        image_ids, doc_embs, idx_timing = encode_documents(
            model, processor, corpus_rows, pages_dir, level, emb_cache, batch_size=args.batch_size
        )
        rankings, q_timing = retrieve_colqwen(
            model, processor, corpus_rows, image_ids, doc_embs, qa_rows, top_k=top_k, query_batch_size=args.query_batch_size
        )
        rank_out = cache_dir / f"rankings_{args.tag}_{level}.jsonl"
        save_rankings(rankings, rank_out)

        test_vi = [r for r in rankings if r.get("split", "test") == "test" and r["language"] == "vi"]
        test_en = [r for r in rankings if r.get("split", "test") == "test" and r["language"] == "en"]
        ev_all = evaluate_ranking_records(rankings, split="test")

        r1_vi = [recall_at_k([it["image_id"] for it in r["results"]], r["evidence_images"], 1) for r in test_vi]
        n5_vi = [ndcg_at_k([it["image_id"] for it in r["results"]], r["evidence_images"], 5) for r in test_vi]
        r1_m, r1_lo, r1_hi = bootstrap_ci95(r1_vi, num_resamples=3000, seed=42)
        n5_m, n5_lo, n5_hi = bootstrap_ci95(n5_vi, num_resamples=3000, seed=43)

        # Optional paired significance test vs zero-shot P3
        delta_vs_p3 = ""
        p_raw_vs_p3 = ""
        p3_rank_path = cache_dir / f"rankings_p3_{level}.jsonl"
        if p3_rank_path.exists() and args.tag != "p3":
            p3_by_q = {
                r["qid"]: r
                for r in load_rankings(p3_rank_path)
                if r.get("split", "test") == "test" and r["language"] == "vi"
            }
            cur_by_q = {r["qid"]: r for r in test_vi}
            common = sorted(q for q in cur_by_q if q in p3_by_q)
            if common:
                sa = [ndcg_at_k([it["image_id"] for it in cur_by_q[q]["results"]], cur_by_q[q]["evidence_images"], 5) for q in common]
                sb = [ndcg_at_k([it["image_id"] for it in p3_by_q[q]["results"]], p3_by_q[q]["evidence_images"], 5) for q in common]
                delta_vs_p3 = round(sum(a - b for a, b in zip(sa, sb)) / len(common), 4)
                p_raw_vs_p3 = paired_bootstrap_pvalue(sa, sb, num_resamples=5000, seed=42)

        row = {
            "tag": args.tag,
            "level": level,
            "vi_recall@1": r1_m,
            "vi_r1_ci95": f"[{r1_lo:.4f}, {r1_hi:.4f}]",
            "vi_ndcg@5": n5_m,
            "vi_ndcg5_ci95": f"[{n5_lo:.4f}, {n5_hi:.4f}]",
            "en_ndcg@5": ev_all.get("lang:en", {}).get("ndcg@5", 0.0) if test_en else 0.0,
            "delta_ndcg5_vs_p3": delta_vs_p3,
            "p_raw_vs_p3": p_raw_vs_p3,
            "index_sec_per_img": idx_timing.get("index_sec_per_image", 0.0),
            "query_ms": q_timing.get("query_latency_ms", 0.0),
        }
        summary_rows.append(row)
        print(f"[{args.tag} | {level}] VI R@1={r1_m:.4f}, VI NDCG@5={n5_m:.4f} {row['vi_ndcg5_ci95']} | Δ vs P3={delta_vs_p3} (p={p_raw_vs_p3})")

    out_csv = results_dir / f"semi_supervised_eval_{args.tag}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[DONE] Saved evaluation summary -> {out_csv}")

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
