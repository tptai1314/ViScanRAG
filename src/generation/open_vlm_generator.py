"""Open-Source Fixed Generator using Qwen2.5-VL-3B-Instruct (4-bit NF4 on T4 16GB).

Ensures long-term reproducibility (2027+) independent of proprietary API lifecycles,
and enables cross-family judging (Gemini 2.5 Flash grading Qwen2.5-VL outputs).

Supports two context modes:
  - `image`:  Passes top-3 retrieved page images (isolates retrieval quality).
  - `native`: Passes OCR/Markdown text for P1/P2/P2b and images for P3/P4
              (measures cascading OCR error propagation to generation).

Usage:
    python -m src.generation.open_vlm_generator --config configs/experiment.yaml --pipelines p1 p2 p2b p3 p4 --context-mode native
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

from src.eval.qa_metrics import anls_score
from src.pipelines.common import (
    load_config,
    load_corpus,
    load_qa,
    load_rankings,
    resolve_image_path,
)
from src.pipelines.p2b_vlm_ocr import load_qwen25_vl

QA_PROMPT = (
    "Answer the user's question strictly using the provided retrieved context. "
    "Reply concisely with ONLY the exact answer phrase in the same language as the question. "
    "If the answer is not present, output: UNANSWERABLE."
)


def _load_cached_text(cache_dir: Path, pipeline: str, level: str, image_id: str) -> str:
    lookup = {
        "p1": ("ocr_p1", "text"),
        "p2": ("md_p2", "markdown"),
        "p2b": ("vlm_ocr_p2b", "text"),
    }
    if pipeline not in lookup:
        return ""
    folder, field = lookup[pipeline]
    p = cache_dir / folder / level / f"{image_id}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get(field, "")
    return ""


def generate_open_vlm(
    model: Any,
    processor: Any,
    cfg: dict[str, Any],
    corpus_by_id: dict[str, dict[str, Any]],
    qa_by_qid: dict[str, dict[str, Any]],
    pipeline: str,
    level: str,
    context_mode: str = "native",
    split_filter: str = "test",
    language_filter: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    import torch

    cache_dir = Path(cfg["paths"]["cache_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    top_k_ctx = int(cfg["generation"].get("top_k_context", 3))
    max_new_tokens = int(cfg["generation"].get("max_output_tokens", 64))
    open_max_side = float(cfg["generation"].get("open_max_side", 768))
    anls_thr = float(cfg["evaluation"].get("anls_threshold", 0.5))

    rank_path = cache_dir / f"rankings_{pipeline}_{level}.jsonl"
    if not rank_path.exists():
        print(f"[SKIP] Missing {rank_path}")
        return []

    rankings = [
        r
        for r in load_rankings(rank_path)
        if (not split_filter or r.get("split", "test") == split_filter)
        and (not language_filter or qa_by_qid[r["qid"]].get("language") == language_filter)
    ]
    if limit:
        rankings = rankings[:limit]

    out_dir = cache_dir / "qa_outputs_open"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{pipeline}_{level}_{context_mode}.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["qid"]] = rec

    results: list[dict[str, Any]] = []
    use_text = (context_mode == "text") or (
        context_mode == "native" and pipeline in ("p1", "p2", "p2b")
    )
    pending_recs = []
    for r in rankings:
        qid = r["qid"]
        if qid in existing:
            results.append(existing[qid])
        else:
            pending_recs.append(r)

    if use_text and pending_recs:
        # Adaptive length-sorted batched text-only inference with OOM fallback
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.padding_side = "left"

        # Prebuild prompts & sort by length so short prompts batch fast without giant padding
        built: list[tuple[dict[str, Any], list[str], str]] = []
        for r in pending_recs:
            qa = qa_by_qid[r["qid"]]
            top_ids = [it["image_id"] for it in r["results"][:top_k_ctx]]
            content: list[dict[str, Any]] = [{"type": "text", "text": QA_PROMPT}]
            for idx, iid in enumerate(top_ids, start=1):
                txt = _load_cached_text(cache_dir, pipeline, level, iid)
                content.append({"type": "text", "text": f"[Document {idx}]\n{txt[:2500]}"})
            content.append({"type": "text", "text": f"Question: {qa['question']}\nAnswer:"})
            prompt_str = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            built.append((r, top_ids, prompt_str))
        built.sort(key=lambda x: len(x[2]))

        def _gen_text_batch(sub: list[tuple[dict[str, Any], list[str], str]]) -> list[tuple[dict[str, Any], list[str], str, float]]:
            prompts_sub = [x[2] for x in sub]
            t0 = time.perf_counter()
            try:
                inputs = processor(text=prompts_sub, padding=True, return_tensors="pt").to(model.device)
                in_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                trimmed = gen_ids[:, in_len:]
                preds = [p.strip() for p in processor.batch_decode(trimmed, skip_special_tokens=True)]
                lat_ms = round((time.perf_counter() - t0) * 1000.0 / max(1, len(sub)), 2)
                del inputs, gen_ids
                return [(r, top_ids, pred, lat_ms) for (r, top_ids, _), pred in zip(sub, preds)]
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and len(sub) > 1:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    mid = len(sub) // 2
                    return _gen_text_batch(sub[:mid]) + _gen_text_batch(sub[mid:])
                raise

        # Group into VRAM-safe adaptive batches: bs=8 (<2000 chars), bs=4 (<4000), bs=2 (>=4000)
        batches: list[list[tuple[dict[str, Any], list[str], str]]] = []
        i = 0
        while i < len(built):
            max_ch = len(built[i][2])
            bs = 8 if max_ch < 2000 else (4 if max_ch < 4000 else 2)
            # Don't mix a much longer item into a large batch
            end = min(len(built), i + bs)
            while end > i + 1 and len(built[end - 1][2]) > max(2000, max_ch * 1.5):
                end -= 1
            batches.append(built[i:end])
            i = end

        for b_idx, batch_items in enumerate(
            tqdm(batches, desc=f"OpenVLM [{pipeline}|{level}|{context_mode}|adaptive]")
        ):
            outs = _gen_text_batch(batch_items)
            with open(out_jsonl, "a", encoding="utf-8") as f:
                for r, top_ids, pred, lat_ms in outs:
                    qid = r["qid"]
                    qa = qa_by_qid[qid]
                    record = {
                        "qid": qid,
                        "split": qa.get("split", "test"),
                        "generator": cfg["generation"].get("open_model", "Qwen/Qwen2.5-VL-3B-Instruct"),
                        "pipeline": pipeline,
                        "level": level,
                        "context_mode": context_mode,
                        "source_dataset": qa["source_dataset"],
                        "language": qa["language"],
                        "question": qa["question"],
                        "ground_truth": qa["answer"],
                        "prediction": pred,
                        "retrieved_top_k": top_ids,
                        "evidence_images": qa["evidence_images"],
                        "hit_in_context": any(e in top_ids for e in qa["evidence_images"]),
                        "anls": round(anls_score(pred, qa["answer"], threshold=anls_thr), 4),
                        "gen_latency_ms": lat_ms,
                    }
                    results.append(record)
                    existing[qid] = record
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if (b_idx + 1) % 8 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return results

    for r in tqdm(pending_recs, desc=f"OpenVLM [{pipeline}|{level}|{context_mode}]"):
        qid = r["qid"]
        qa = qa_by_qid[qid]
        top_ids = [it["image_id"] for it in r["results"][:top_k_ctx]]

        content = [{"type": "text", "text": QA_PROMPT}]
        pil_images: list[Image.Image] = []

        for idx, iid in enumerate(top_ids, start=1):
            img_path = resolve_image_path(corpus_by_id[iid], pages_dir, level)
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                scale = min(1.0, open_max_side / max(1, max(w, h)))
                if scale < 1.0:
                    rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
                pil_images.append(rgb)
            content.append({"type": "image", "image": pil_images[-1]})

        content.append({"type": "text", "text": f"Question: {qa['question']}\nAnswer:"})
        messages = [{"role": "user", "content": content}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        t0 = time.perf_counter()
        inputs = processor(
            text=[prompt],
            images=pil_images if pil_images else None,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
        pred = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        del inputs, gen_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        record = {
            "qid": qid,
            "split": qa.get("split", "test"),
            "generator": cfg["generation"].get("open_model", "Qwen/Qwen2.5-VL-3B-Instruct"),
            "pipeline": pipeline,
            "level": level,
            "context_mode": context_mode,
            "source_dataset": qa["source_dataset"],
            "language": qa["language"],
            "question": qa["question"],
            "ground_truth": qa["answer"],
            "prediction": pred,
            "retrieved_top_k": top_ids,
            "evidence_images": qa["evidence_images"],
            "hit_in_context": any(e in top_ids for e in qa["evidence_images"]),
            "anls": round(anls_score(pred, qa["answer"], threshold=anls_thr), 4),
            "gen_latency_ms": lat_ms,
        }
        results.append(record)
        existing[qid] = record
        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Open-Source Qwen2.5-VL-3B Generator.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=None,
        help="Pipelines to evaluate (defaults to config generation.qa_pipelines).",
    )
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--context-mode", choices=["image", "text", "native"], default="native")
    parser.add_argument("--split", default="test")
    parser.add_argument("--language", default=None, help="Optional language filter (e.g., vi).")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipelines = args.pipelines or cfg["generation"].get(
        "qa_pipelines", ["p1", "p2b", "p3", "p4_adaptive"]
    )
    corpus_by_id = {r["image_id"]: r for r in load_corpus(cfg["paths"]["corpus_file"])}
    qa_by_qid = {q["qid"]: q for q in load_qa(cfg["paths"]["qa_file"])}
    model_name = cfg["generation"].get("open_model", "Qwen/Qwen2.5-VL-3B-Instruct")
    model, processor = load_qwen25_vl(model_name, load_in_4bit=True)

    all_recs: list[dict[str, Any]] = []
    for p in pipelines:
        for lvl in args.levels:
            all_recs.extend(
                generate_open_vlm(
                    model,
                    processor,
                    cfg,
                    corpus_by_id,
                    qa_by_qid,
                    p,
                    lvl,
                    context_mode=args.context_mode,
                    split_filter=args.split,
                    language_filter=args.language,
                    limit=args.limit,
                )
            )

    if all_recs:
        results_dir = Path(cfg["paths"]["results_dir"])
        results_dir.mkdir(parents=True, exist_ok=True)
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for rec in all_recs:
            grouped.setdefault((rec["pipeline"], rec["level"], rec["language"]), []).append(rec)
        rows = []
        for (p, lvl, lang), items in sorted(grouped.items()):
            n = len(items)
            rows.append(
                {
                    "generator": model_name,
                    "context_mode": args.context_mode,
                    "pipeline": p,
                    "level": lvl,
                    "language": lang,
                    "num_queries": n,
                    "hit_in_top3": round(sum(1 for x in items if x["hit_in_context"]) / n, 4),
                    "mean_anls": round(sum(x["anls"] for x in items) / n, 4),
                    "avg_gen_latency_ms": round(sum(x["gen_latency_ms"] for x in items) / n, 2),
                }
            )
        out_csv = results_dir / f"main_results_open_{args.context_mode}.csv"
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[DONE] Saved open-source QA summary -> {out_csv}")


if __name__ == "__main__":
    main()
