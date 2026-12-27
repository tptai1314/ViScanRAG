"""End-to-End Vietnamese QA ANLS evaluation for Semi-Supervised AnchorPatch models.

Reuses the exact Qwen2.5-VL-3B-Instruct (4-bit NF4, greedy, max 64 tokens, top-3 page images,
open_max_side=768, ANLS tau=0.5) protocol from `open_vlm_generator.py`, with:
  - Persistent deterministic `(level, qid, top_ids)` JSONL answer cache
  - In-memory LRU cache for resized PIL images (eliminates redundant disk I/O & bicubic resizes)
  - Optional batched inference (`--batch-size`, left-padded, automatic OOM fallback to bs=1)
  - Optional confidence-gated Adaptive Top-1/Top-3 context (`--adaptive-margin`)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

from src.eval.analyze_results import bootstrap_ci95
from src.eval.qa_metrics import anls_score
from src.eval.retrieval_metrics import paired_bootstrap_pvalue
from src.generation.open_vlm_generator import QA_PROMPT
from src.pipelines.common import (
    load_config,
    load_corpus,
    load_qa,
    load_rankings,
    resolve_image_path,
)
from src.pipelines.p2b_vlm_ocr import load_qwen25_vl

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _cache_key(level: str, qid: str, top_ids: list[str]) -> str:
    return f"{level}|{qid}|{'|'.join(top_ids)}"


@lru_cache(maxsize=512)
def _load_resized_pil(img_path_str: str, max_side: int) -> Image.Image:
    with Image.open(img_path_str) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, float(max_side) / max(1, max(w, h)))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC)
        rgb.load()
        return rgb


def _load_pil_images(
    top_ids: list[str],
    corpus_by_id: dict[str, dict[str, Any]],
    pages_dir: Path,
    level: str,
    max_side: int,
) -> list[Image.Image]:
    return [
        _load_resized_pil(str(resolve_image_path(corpus_by_id[iid], pages_dir, level)), max_side)
        for iid in top_ids
    ]


def _select_top_ids(rec: dict[str, Any], top_k_ctx: int, adaptive_margin: float) -> list[str]:
    res = rec["results"][:top_k_ctx]
    if adaptive_margin > 0.0 and len(res) >= 2:
        s1 = float(res[0].get("score", 0.0))
        s2 = float(res[1].get("score", 0.0))
        if (s1 - s2) >= adaptive_margin:
            return [res[0]["image_id"]]
    return [it["image_id"] for it in res]


def _infer_single(
    model: Any,
    processor: Any,
    question: str,
    top_ids: list[str],
    corpus_by_id: dict[str, dict[str, Any]],
    pages_dir: Path,
    level: str,
    open_max_side: int,
    max_new_tokens: int,
) -> tuple[str, float]:
    import torch

    for side in (open_max_side, 640, 512):
        pil_images = _load_pil_images(top_ids, corpus_by_id, pages_dir, level, side)
        content: list[dict[str, Any]] = [{"type": "text", "text": QA_PROMPT}]
        for im in pil_images:
            content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": f"Question: {question}\nAnswer:"})
        messages = [{"role": "user", "content": content}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        t0 = time.perf_counter()
        try:
            inputs = processor(
                text=[prompt],
                images=pil_images,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
            pred = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            del inputs, gen_ids
            return pred, lat_ms
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and side > 512:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise
    raise RuntimeError("Unreachable inference fallback")


def _infer_batch(
    model: Any,
    processor: Any,
    batch_items: list[tuple[str, str, str, list[str]]],
    qa_by_qid: dict[str, dict[str, Any]],
    corpus_by_id: dict[str, dict[str, Any]],
    pages_dir: Path,
    open_max_side: int,
    max_new_tokens: int,
) -> list[tuple[str, float]]:
    import torch

    if len(batch_items) == 1:
        _, lvl, qid, top_ids = batch_items[0]
        return [
            _infer_single(
                model, processor, qa_by_qid[qid]["question"], top_ids,
                corpus_by_id, pages_dir, lvl, open_max_side, max_new_tokens,
            )
        ]

    prompts: list[str] = []
    all_images: list[Image.Image] = []
    for _, lvl, qid, top_ids in batch_items:
        pil_images = _load_pil_images(top_ids, corpus_by_id, pages_dir, lvl, open_max_side)
        content: list[dict[str, Any]] = [{"type": "text", "text": QA_PROMPT}]
        for im in pil_images:
            content.append({"type": "image", "image": im})
            all_images.append(im)
        content.append({"type": "text", "text": f"Question: {qa_by_qid[qid]['question']}\nAnswer:"})
        prompts.append(processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))

    t0 = time.perf_counter()
    try:
        inputs = processor(
            text=prompts,
            images=all_images,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
        preds = [p.strip() for p in processor.batch_decode(trimmed, skip_special_tokens=True)]
        per_ms = round(((time.perf_counter() - t0) * 1000.0) / len(batch_items), 2)
        del inputs, gen_ids
        return [(p, per_ms) for p in preds]
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return [
                _infer_single(
                    model, processor, qa_by_qid[qid]["question"], top_ids,
                    corpus_by_id, pages_dir, lvl, open_max_side, max_new_tokens,
                )
                for _, lvl, qid, top_ids in batch_items
            ]
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-End Vietnamese QA ANLS eval for AnchorPatch.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--tags",
        nargs="+",
        default=[
            "p3",
            "p3_sup_only_u0",
            "p3_cons_only_doc3750_e1",
        ],
    )
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--adaptive-margin",
        type=float,
        default=0.0,
        help="Optional MaxSim Rank1-Rank2 margin to drop context from top-3 to top-1 (0 disables).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    corpus_by_id = {r["image_id"]: r for r in load_corpus(cfg["paths"]["corpus_file"])}
    qa_by_qid = {q["qid"]: q for q in load_qa(cfg["paths"]["qa_file"])}

    model_name = cfg["generation"].get("open_model", "Qwen/Qwen2.5-VL-3B-Instruct")
    top_k_ctx = int(cfg["generation"].get("top_k_context", 3))
    max_new_tokens = int(cfg["generation"].get("max_output_tokens", 64))
    open_max_side = int(cfg["generation"].get("open_max_side", 768))
    anls_thr = float(cfg["evaluation"].get("anls_threshold", 0.5))

    out_dir = cache_dir / "qa_outputs_open"
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_cache_path = out_dir / "exact_top3_cache.jsonl"

    shared_cache: dict[str, dict[str, Any]] = {}
    if shared_cache_path.exists():
        for line in shared_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                shared_cache[rec["key"]] = rec

    work_by_tag_lvl: dict[tuple[str, str], list[dict[str, Any]]] = {}
    missing_keys: list[tuple[str, str, str, list[str]]] = []
    seen_missing: set[str] = set()
    for tag in args.tags:
        for lvl in args.levels:
            rp = cache_dir / f"rankings_{tag}_{lvl}.jsonl"
            if not rp.exists():
                raise FileNotFoundError(f"Missing ranking file: {rp}")
            recs = [
                r for r in load_rankings(rp)
                if r.get("split", "test") == "test" and r["language"] == "vi"
            ]
            work_by_tag_lvl[(tag, lvl)] = recs
            for r in recs:
                top_ids = _select_top_ids(r, top_k_ctx, args.adaptive_margin)
                k = _cache_key(lvl, r["qid"], top_ids)
                if k not in shared_cache and k not in seen_missing:
                    seen_missing.add(k)
                    missing_keys.append((k, lvl, r["qid"], top_ids))

    print(
        f"[INFO] Evaluating {len(args.tags)} tags x {len(args.levels)} levels "
        f"(bs={args.batch_size}, adaptive_margin={args.adaptive_margin}, cached={len(shared_cache)}, to_generate={len(missing_keys)})"
    )

    if missing_keys:
        import torch

        model, processor = load_qwen25_vl(model_name, load_in_4bit=True)
        if hasattr(processor, "tokenizer"):
            processor.tokenizer.padding_side = "left"

        bs = max(1, int(args.batch_size))
        pbar = tqdm(total=len(missing_keys), desc=f"Qwen2.5-VL-3B QA (bs={bs})")
        batches_done = 0
        with open(shared_cache_path, "a", encoding="utf-8") as cf:
            for i in range(0, len(missing_keys), bs):
                batch = missing_keys[i : i + bs]
                outs = _infer_batch(
                    model, processor, batch, qa_by_qid, corpus_by_id,
                    pages_dir, open_max_side, max_new_tokens,
                )
                for (k, lvl, qid, top_ids), (pred, lat_ms) in zip(batch, outs):
                    qa = qa_by_qid[qid]
                    entry = {
                        "key": k,
                        "level": lvl,
                        "qid": qid,
                        "top_ids": top_ids,
                        "prediction": pred,
                        "anls": round(anls_score(pred, qa["answer"], threshold=anls_thr), 4),
                        "gen_latency_ms": lat_ms,
                    }
                    shared_cache[k] = entry
                    cf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                cf.flush()
                pbar.update(len(batch))
                batches_done += 1
                if batches_done % 50 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        pbar.close()

        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    anls_by_tag_lvl: dict[tuple[str, str], dict[str, float]] = {}
    summary_rows: list[dict[str, Any]] = []
    suffix = f"_adp{args.adaptive_margin:g}" if args.adaptive_margin > 0 else ""

    for tag in args.tags:
        for lvl in args.levels:
            recs = work_by_tag_lvl[(tag, lvl)]
            out_jsonl = out_dir / f"{tag}_{lvl}_image{suffix}.jsonl"
            tag_records: list[dict[str, Any]] = []
            q_anls: dict[str, float] = {}
            for r in recs:
                qid = r["qid"]
                qa = qa_by_qid[qid]
                top_ids = _select_top_ids(r, top_k_ctx, args.adaptive_margin)
                ent = shared_cache[_cache_key(lvl, qid, top_ids)]
                q_anls[qid] = float(ent["anls"])
                tag_records.append(
                    {
                        "qid": qid,
                        "split": qa.get("split", "test"),
                        "generator": model_name,
                        "pipeline": tag,
                        "level": lvl,
                        "context_mode": "image",
                        "source_dataset": qa["source_dataset"],
                        "language": qa["language"],
                        "question": qa["question"],
                        "ground_truth": qa["answer"],
                        "prediction": ent["prediction"],
                        "retrieved_top_k": top_ids,
                        "num_ctx_imgs": len(top_ids),
                        "evidence_images": qa["evidence_images"],
                        "hit_in_context": any(e in top_ids for e in qa["evidence_images"]),
                        "anls": ent["anls"],
                        "gen_latency_ms": ent["gen_latency_ms"],
                    }
                )
            with open(out_jsonl, "w", encoding="utf-8") as f:
                for rec in tag_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            anls_by_tag_lvl[(tag, lvl)] = q_anls

            scores = [q_anls[r["qid"]] for r in recs]
            mean_a, ci_lo, ci_hi = bootstrap_ci95(scores, num_resamples=3000, seed=42)
            hit3 = round(sum(1 for x in tag_records if x["hit_in_context"]) / len(tag_records), 4)
            avg_ctx = round(sum(x["num_ctx_imgs"] for x in tag_records) / len(tag_records), 2)
            avg_ms = round(sum(x["gen_latency_ms"] for x in tag_records) / len(tag_records), 2)

            d_p3 = p_p3 = d_sup = p_sup = ""
            if tag != "p3" and ("p3", lvl) in anls_by_tag_lvl:
                common = sorted(q_anls.keys())
                sa = [q_anls[q] for q in common]
                sb = [anls_by_tag_lvl[("p3", lvl)][q] for q in common]
                d_p3 = round(sum(a - b for a, b in zip(sa, sb)) / len(common), 4)
                p_p3 = paired_bootstrap_pvalue(sa, sb, num_resamples=5000, seed=42)
            if tag not in ("p3", "p3_sup_only_u0") and ("p3_sup_only_u0", lvl) in anls_by_tag_lvl:
                common = sorted(q_anls.keys())
                sa = [q_anls[q] for q in common]
                sb = [anls_by_tag_lvl[("p3_sup_only_u0", lvl)][q] for q in common]
                d_sup = round(sum(a - b for a, b in zip(sa, sb)) / len(common), 4)
                p_sup = paired_bootstrap_pvalue(sa, sb, num_resamples=5000, seed=42)

            row = {
                "tag": tag,
                "level": lvl,
                "num_queries": len(tag_records),
                "avg_ctx_imgs": avg_ctx,
                "hit_in_ctx": hit3,
                "vi_anls": mean_a,
                "vi_anls_ci95": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
                "delta_vs_p3": d_p3,
                "p_vs_p3": p_p3,
                "delta_vs_sup": d_sup,
                "p_vs_sup": p_sup,
                "avg_gen_ms": avg_ms,
            }
            summary_rows.append(row)
            print(
                f"[{tag} | {lvl}] Hit={hit3:.4f} (ctx={avg_ctx}), VI ANLS={mean_a:.4f} {row['vi_anls_ci95']} | "
                f"vs P3={d_p3} (p={p_p3}) | vs sup={d_sup} (p={p_sup}) | {avg_ms}ms"
            )

    out_csv = results_dir / f"semi_supervised_qa_anls{suffix}.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[DONE] Saved QA summary -> {out_csv}")

    seed_tags = [
        "p3_cons_only_doc3750_e1",
        "p3_cons_only_doc3750_e1_s102",
        "p3_cons_only_doc3750_e1_s202",
    ]
    if all((t, "clean") in anls_by_tag_lvl for t in seed_tags):
        ms_rows: list[dict[str, Any]] = []
        print("\n=== 3-SEED END-TO-END QA ANLS (MEAN +/- STD) ===")
        for lvl in args.levels:
            seed_means = [
                sum(anls_by_tag_lvl[(t, lvl)].values()) / len(anls_by_tag_lvl[(t, lvl)])
                for t in seed_tags
            ]
            seed_hits = [
                next(r["hit_in_ctx"] for r in summary_rows if r["tag"] == t and r["level"] == lvl)
                for t in seed_tags
            ]
            common = sorted(anls_by_tag_lvl[(seed_tags[0], lvl)].keys())
            avg_q = [
                sum(anls_by_tag_lvl[(t, lvl)][q] for t in seed_tags) / len(seed_tags)
                for q in common
            ]
            p3_q = [anls_by_tag_lvl[("p3", lvl)][q] for q in common]
            sup_q = [anls_by_tag_lvl[("p3_sup_only_u0", lvl)][q] for q in common]
            d_p3 = sum(a - b for a, b in zip(avg_q, p3_q)) / len(common)
            p_p3 = paired_bootstrap_pvalue(avg_q, p3_q, num_resamples=5000, seed=42)
            d_sup = sum(a - b for a, b in zip(avg_q, sup_q)) / len(common)
            p_sup = paired_bootstrap_pvalue(avg_q, sup_q, num_resamples=5000, seed=42)

            m_a, sd_a = statistics.mean(seed_means), statistics.stdev(seed_means)
            m_h, sd_h = statistics.mean(seed_hits), statistics.stdev(seed_hits)
            print(
                f"{lvl.upper():6s}: Hit={m_h:.4f}+/-{sd_h:.4f} | VI ANLS={m_a:.4f}+/-{sd_a:.4f} {[round(x,4) for x in seed_means]} | "
                f"vs P3={d_p3:+.4f} (p={p_p3:.4f}) | vs sup={d_sup:+.4f} (p={p_sup:.4f})"
            )
            ms_rows.append(
                {
                    "level": lvl,
                    "hit3_mean": round(m_h, 4),
                    "hit3_std": round(sd_h, 4),
                    "vi_anls_mean": round(m_a, 4),
                    "vi_anls_std": round(sd_a, 4),
                    "delta_vs_p3": round(d_p3, 4),
                    "p_vs_p3": round(p_p3, 4),
                    "delta_vs_sup": round(d_sup, 4),
                    "p_vs_sup": round(p_sup, 4),
                }
            )
        ms_csv = results_dir / f"semi_supervised_qa_multiseed_doc3750{suffix}.csv"
        with open(ms_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ms_rows[0].keys()))
            w.writeheader()
            w.writerows(ms_rows)
        print(f"[DONE] Saved 3-seed QA summary -> {ms_csv}")


if __name__ == "__main__":
    main()
