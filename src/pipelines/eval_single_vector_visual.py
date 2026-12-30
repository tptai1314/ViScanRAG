"""Q1 Component: Single-Vector Visual Document Retriever Baseline (SigLIP-2 So400M Multilingual).

Provides a clean single-vector OCR-free visual baseline alongside multi-vector ColQwen2.5
on the exact same unified 8 GB RTX 4060 GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

from src.eval.retrieval_metrics import evaluate_rankings, paired_bootstrap_pvalue
from src.pipelines.common import (
    load_config,
    load_corpus,
    load_qa,
    load_rankings,
    resolve_image_path,
    save_rankings,
)


def evaluate_siglip2(
    cfg: dict[str, Any],
    model_name: str = "google/siglip2-base-patch16-384",
    levels: list[str] = ["clean", "mild", "severe"],
    batch_size: int = 32,
    tag: str = "siglip2_base384",
) -> None:
    cache_dir = Path(cfg["paths"]["cache_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Single-Vector Visual] Loading {model_name} on {device} (bf16)...")
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
    model.eval()

    # Pre-encode all queries once
    t_q0 = time.perf_counter()
    q_embs: dict[str, torch.Tensor] = {}
    q_batch = 32
    with torch.inference_mode():
        for i in range(0, len(qa_rows), q_batch):
            sub = qa_rows[i : i + q_batch]
            texts = [q["question"] for q in sub]
            inp = processor(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
            feats = model.get_text_features(**inp)
            feats = F.normalize(feats.float(), dim=-1).cpu()
            for q, f in zip(sub, feats):
                q_embs[q["qid"]] = f
    query_ms = round((time.perf_counter() - t_q0) * 1000.0 / max(1, len(qa_rows)), 2)

    by_ds_corpus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in corpus_rows:
        by_ds_corpus[r["source_dataset"]].append(r)

    summary_rows: list[dict[str, Any]] = []
    for level in levels:
        t0 = time.perf_counter()
        img_embs: dict[str, torch.Tensor] = {}
        with torch.inference_mode():
            for i in tqdm(range(0, len(corpus_rows), batch_size), desc=f"SigLIP2 [{level}]"):
                sub = corpus_rows[i : i + batch_size]
                imgs = []
                for r in sub:
                    with Image.open(resolve_image_path(r, pages_dir, level)) as im:
                        imgs.append(im.convert("RGB"))
                inp = processor(images=imgs, return_tensors="pt").to(device)
                feats = model.get_image_features(**inp)
                feats = F.normalize(feats.float(), dim=-1).cpu()
                for r, f in zip(sub, feats):
                    img_embs[r["image_id"]] = f
        idx_sec_per_img = round((time.perf_counter() - t0) / max(1, len(corpus_rows)), 4)

        # Within-dataset retrieval
        ds_mats: dict[str, tuple[list[str], torch.Tensor]] = {}
        for ds, rows in by_ds_corpus.items():
            ids = [r["image_id"] for r in rows]
            mat = torch.stack([img_embs[iid] for iid in ids], dim=0)
            ds_mats[ds] = (ids, mat)

        records: list[dict[str, Any]] = []
        for q in qa_rows:
            ds = q["source_dataset"]
            ids, mat = ds_mats[ds]
            scores = (mat @ q_embs[q["qid"]]).tolist()
            ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)[:20]
            records.append({
                "qid": q["qid"],
                "split": q.get("split", "test"),
                "language": q["language"],
                "source_dataset": ds,
                "evidence_images": q["evidence_images"],
                "results": [{"image_id": iid, "score": round(float(sc), 5)} for iid, sc in ranked],
            })

        rank_path = cache_dir / f"rankings_{tag}_{level}.jsonl"
        save_rankings(records, rank_path)

        def _eval_recs(recs: list[dict[str, Any]]) -> dict[str, float]:
            preds = {r["qid"]: [x["image_id"] for x in r["results"]] for r in recs}
            gts = {r["qid"]: r["evidence_images"] for r in recs}
            return evaluate_rankings(preds, gts)

        test_recs = [r for r in records if r.get("split", "test") == "test"]
        vi_recs = [r for r in test_recs if r["language"] == "vi"]
        en_recs = [r for r in test_recs if r["language"] == "en"]
        vi_m = _eval_recs(vi_recs)
        en_m = _eval_recs(en_recs)

        row = {
            "tag": tag,
            "model": model_name,
            "level": level,
            "vi_r1": round(vi_m["recall@1"] * 100.0, 2),
            "vi_ndcg5": round(vi_m["ndcg@5"] * 100.0, 2),
            "en_ndcg5": round(en_m["ndcg@5"] * 100.0, 2),
            "index_sec_per_img": idx_sec_per_img,
            "query_ms": query_ms,
        }
        for ds in ("viocrvqa", "viinfographicvqa", "vitextvqa"):
            sub_m = _eval_recs([r for r in vi_recs if r["source_dataset"] == ds])
            row[f"{ds}_ndcg5"] = round(sub_m["ndcg@5"] * 100.0, 2)
        summary_rows.append(row)
        print(f"[{tag} | {level}] VI R@1={row['vi_r1']:.2f}%, VI NDCG@5={row['vi_ndcg5']:.2f}%, EN={row['en_ndcg5']:.2f}%, idx={idx_sec_per_img:.3f}s/img")

    out_csv = results_dir / "q1_single_vector_siglip2.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[DONE] Saved single-vector visual baseline -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--model", default="google/siglip2-base-patch16-384")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate_siglip2(cfg, model_name=args.model, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
