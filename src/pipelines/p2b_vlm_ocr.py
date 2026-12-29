"""Pipeline P2b: Modern VLM-OCR Baseline (Qwen2.5-VL-3B-Instruct 4-bit + BGE-M3).

Addresses the concern that traditional PaddleOCR/RapidOCR may be weak on Vietnamese
diacritics by adding a strong modern Vision-Language OCR transcription branch running
in 4-bit NF4 (auto-selects `bfloat16` when supported by CUDA, falling back to `float16`).

Caches per-image transcriptions under `artifacts_cache/vlm_ocr_p2b/{level}/{image_id}.json`,
computes CER/WER/DER vs. Clean, and encodes with `BAAI/bge-m3`.

Usage:
    python -m src.pipelines.p2b_vlm_ocr --config configs/experiment.yaml --levels clean mild severe
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

from src.eval.qa_metrics import ocr_quality_metrics
from src.pipelines.common import (
    BGEM3Retriever,
    evaluate_ranking_records,
    load_config,
    load_corpus,
    load_qa,
    resolve_image_path,
    save_rankings,
)

VLM_OCR_PROMPT = (
    "Transcribe all visible text, headings, labels, and tables from this image verbatim "
    "in reading order, preserving exact Vietnamese diacritics and numbers. "
    "Output only the transcribed text in clean Markdown without commentary."
)


def _preferred_cuda_dtype() -> Any:
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_qwen25_vl(model_name: str, load_in_4bit: bool = True) -> tuple[Any, Any]:
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    compute_dtype = _preferred_cuda_dtype()
    quant_cfg = None
    if load_in_4bit and torch.cuda.is_available():
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    load_kwargs: dict[str, Any] = {
        "torch_dtype": compute_dtype,
        "device_map": "auto" if torch.cuda.is_available() else "cpu",
        "quantization_config": quant_cfg,
    }
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, attn_implementation="sdpa", **load_kwargs
        ).eval()
    except TypeError:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, **load_kwargs
        ).eval()

    processor = AutoProcessor.from_pretrained(model_name)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    return model, processor


def _load_resized_rgb(img_path: Path, max_side: int = 768) -> Image.Image:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, float(max_side) / max(1, max(w, h)))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        return rgb


def transcribe_image(
    model: Any,
    processor: Any,
    img_path: Path,
    max_new_tokens: int = 384,
    max_side: int = 768,
) -> str:
    import torch

    rgb = _load_resized_rgb(img_path, max_side=max_side)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb},
                {"type": "text", "text": VLM_OCR_PROMPT},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text_prompt], images=[rgb], padding=True, return_tensors="pt").to(
        model.device
    )
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
    out_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    del inputs, gen_ids
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_text


def transcribe_images_batch(
    model: Any,
    processor: Any,
    img_paths: list[Path],
    max_new_tokens: int = 384,
    max_side: int = 768,
) -> list[str]:
    import torch

    if len(img_paths) == 1:
        return [transcribe_image(model, processor, img_paths[0], max_new_tokens=max_new_tokens, max_side=max_side)]

    rgbs = [_load_resized_rgb(p, max_side=max_side) for p in img_paths]
    prompts = []
    for rgb in rgbs:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb},
                    {"type": "text", "text": VLM_OCR_PROMPT},
                ],
            }
        ]
        prompts.append(
            processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    try:
        inputs = processor(text=prompts, images=rgbs, padding=True, return_tensors="pt").to(
            model.device
        )
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = gen_ids[:, in_len:]
        outs = [t.strip() for t in processor.batch_decode(trimmed, skip_special_tokens=True)]
        del inputs, gen_ids
        return outs
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and torch.cuda.is_available():
            torch.cuda.empty_cache()
            if len(img_paths) > 2:
                mid = len(img_paths) // 2
                print(f"[WARN] OOM on batch of {len(img_paths)}; splitting into {mid}+{len(img_paths)-mid}.")
                return (
                    transcribe_images_batch(model, processor, img_paths[:mid], max_new_tokens=max_new_tokens, max_side=max_side)
                    + transcribe_images_batch(model, processor, img_paths[mid:], max_new_tokens=max_new_tokens, max_side=max_side)
                )
            print(f"[WARN] OOM on batch of {len(img_paths)}; falling back to batch_size=1.")
            return [
                transcribe_image(model, processor, p, max_new_tokens=max_new_tokens, max_side=max_side)
                for p in img_paths
            ]
        raise


def run_vlm_ocr_for_level(
    corpus_rows: list[dict[str, Any]],
    pages_dir: Path,
    cache_dir: Path,
    level: str,
    model_name: str,
    limit: int | None = None,
    ocr_batch_size: int = 4,
    max_side: int = 768,
    max_new_tokens: int = 384,
    shared_state: dict[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, float]]:
    level_cache = cache_dir / "vlm_ocr_p2b" / level
    level_cache.mkdir(parents=True, exist_ok=True)

    rows = corpus_rows[:limit] if limit else corpus_rows
    texts: dict[str, str] = {}
    times: list[float] = []
    pending_rows: list[dict[str, Any]] = []

    for row in rows:
        iid = row["image_id"]
        cache_file = level_cache / f"{iid}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            texts[iid] = cached["text"]
            times.append(float(cached.get("elapsed_sec", 0.0)))
        else:
            pending_rows.append(row)

    if pending_rows:
        state = shared_state if shared_state is not None else {}
        if "model" not in state:
            state["model"], state["processor"] = load_qwen25_vl(model_name, load_in_4bit=True)
        model, processor = state["model"], state["processor"]

        bs = max(1, int(ocr_batch_size))
        pending_rows.sort(key=lambda r: int(r.get("width") or 0) * int(r.get("height") or 0))
        # Adaptive batching: full bs (e.g. 8) for <=900k-pixel pages; cap at 4 for giant tall infographics
        row_batches: list[list[dict[str, Any]]] = []
        cur_b: list[dict[str, Any]] = []
        for r in pending_rows:
            area = int(r.get("width") or 0) * int(r.get("height") or 0)
            lim = min(bs, 4) if area > 900_000 else bs
            cur_b.append(r)
            if len(cur_b) >= lim:
                row_batches.append(cur_b)
                cur_b = []
        if cur_b:
            row_batches.append(cur_b)

        for b_num, batch_rows in enumerate(tqdm(row_batches, desc=f"P2b VLM-OCR [{level}]")):
            img_paths = [resolve_image_path(r, pages_dir, level) for r in batch_rows]
            t0 = time.perf_counter()
            try:
                batch_texts = transcribe_images_batch(
                    model,
                    processor,
                    img_paths,
                    max_new_tokens=max_new_tokens,
                    max_side=max_side,
                )
            except Exception as exc:
                print(f"[WARN] Batch VLM-OCR failed ({exc}); retrying images individually.")
                batch_texts = []
                for p in img_paths:
                    try:
                        batch_texts.append(
                            transcribe_image(
                                model,
                                processor,
                                p,
                                max_new_tokens=max_new_tokens,
                                max_side=max_side,
                            )
                        )
                    except Exception as inner_exc:
                        print(f"[WARN] VLM-OCR failed on {p}: {inner_exc}")
                        batch_texts.append("")
            per_img_sec = (time.perf_counter() - t0) / max(1, len(batch_rows))

            for row, text in zip(batch_rows, batch_texts):
                iid = row["image_id"]
                cache_file = level_cache / f"{iid}.json"
                cache_file.write_text(
                    json.dumps(
                        {
                            "image_id": iid,
                            "level": level,
                            "language": row["language"],
                            "source_dataset": row["source_dataset"],
                            "elapsed_sec": round(per_img_sec, 4),
                            "text": text,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                texts[iid] = text
                times.append(per_img_sec)

    stats = {
        "ocr_total_sec": round(sum(times), 3),
        "ocr_sec_per_image": round(sum(times) / max(1, len(times)), 4),
        "empty_ocr_pages": sum(1 for t in texts.values() if not t.strip()),
    }
    return texts, stats


def compute_ocr_quality_summary(
    corpus_rows: list[dict[str, Any]],
    clean_texts: dict[str, str],
    degraded_by_level: dict[str, dict[str, str]],
    pipeline_name: str,
    out_csv: Path,
) -> list[dict[str, Any]]:
    vi_rows = [r for r in corpus_rows if r["language"] == "vi"]
    summary: list[dict[str, Any]] = []
    for level, deg_texts in degraded_by_level.items():
        by_ds: dict[str, list[dict[str, float]]] = {}
        for r in vi_rows:
            iid = r["image_id"]
            ref = clean_texts.get(iid, "")
            hyp = deg_texts.get(iid, "")
            if not ref.strip():
                continue
            by_ds.setdefault(r["source_dataset"], []).append(ocr_quality_metrics(ref, hyp))

        all_m: list[dict[str, float]] = []
        for ds, ms in sorted(by_ds.items()):
            all_m.extend(ms)
            summary.append(
                {
                    "pipeline": pipeline_name,
                    "level": level,
                    "scope": ds,
                    "num_images": len(ms),
                    "mean_cer": round(sum(x["cer"] for x in ms) / len(ms), 4),
                    "mean_wer": round(sum(x["wer"] for x in ms) / len(ms), 4),
                    "mean_cer_no_diacritics": round(
                        sum(x["cer_no_diacritics"] for x in ms) / len(ms), 4
                    ),
                    "mean_der": round(sum(x["der"] for x in ms) / len(ms), 4),
                }
            )
        if all_m:
            summary.append(
                {
                    "pipeline": pipeline_name,
                    "level": level,
                    "scope": "all_vi",
                    "num_images": len(all_m),
                    "mean_cer": round(sum(x["cer"] for x in all_m) / len(all_m), 4),
                    "mean_wer": round(sum(x["wer"] for x in all_m) / len(all_m), 4),
                    "mean_cer_no_diacritics": round(
                        sum(x["cer_no_diacritics"] for x in all_m) / len(all_m), 4
                    ),
                    "mean_der": round(sum(x["der"] for x in all_m) / len(all_m), 4),
                }
            )

    if summary:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pipeline P2b (Qwen2.5-VL OCR + BGE-M3).")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--ocr-only", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=16, help="BGE-M3 embedding batch size.")
    parser.add_argument("--ocr-batch-size", type=int, default=None, help="VLM-OCR batch size (default from config).")
    parser.add_argument("--max-side", type=int, default=None, help="Cap image long side in px (default from config).")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max OCR output tokens (default from config).")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pages_dir = Path(cfg["paths"]["pages_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    ret_cfg = cfg["retrieval"]
    model_name = ret_cfg.get("vlm_ocr_model", "Qwen/Qwen2.5-VL-3B-Instruct")
    ocr_batch_size = args.ocr_batch_size or int(ret_cfg.get("vlm_ocr_batch_size", 4))
    max_side = args.max_side or int(ret_cfg.get("vlm_ocr_max_side", 768))
    max_new_tokens = args.max_new_tokens or int(ret_cfg.get("vlm_ocr_max_new_tokens", 384))

    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])

    texts_by_level: dict[str, dict[str, str]] = {}
    stats_by_level: dict[str, dict[str, float]] = {}
    shared_state: dict[str, Any] = {}

    for level in args.levels:
        texts, st = run_vlm_ocr_for_level(
            corpus_rows,
            pages_dir,
            cache_dir,
            level,
            model_name,
            limit=args.limit,
            ocr_batch_size=ocr_batch_size,
            max_side=max_side,
            max_new_tokens=max_new_tokens,
            shared_state=shared_state,
        )
        texts_by_level[level] = texts
        stats_by_level[level] = st
        print(f"[P2b VLM-OCR {level}] {st}")

    # Explicitly release Qwen2.5-VL from VRAM before loading BGE-M3 (critical on 12GB laptops)
    if shared_state:
        shared_state.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if "clean" in texts_by_level:
        deg = {k: v for k, v in texts_by_level.items() if k != "clean"}
        if deg:
            compute_ocr_quality_summary(
                corpus_rows,
                texts_by_level["clean"],
                deg,
                "p2b_vlm_ocr",
                results_dir / "der_p2b_summary.csv",
            )

    if args.ocr_only:
        return

    retriever = BGEM3Retriever(
        model_name=cfg["retrieval"]["bge_model"],
        device=args.device,
        batch_size=args.batch_size,
    )
    active_corpus = corpus_rows[: args.limit] if args.limit else corpus_rows
    active_ids = {r["image_id"] for r in active_corpus}
    active_qa = [
        q for q in qa_rows if any(e in active_ids for e in q["evidence_images"])
    ]

    for level in args.levels:
        records, ret_timing = retriever.retrieve_page_level(
            corpus_rows=active_corpus,
            texts_by_image_id=texts_by_level[level],
            qa_rows=active_qa,
            top_k=20,
            within_language=True,
        )
        rank_path = cache_dir / f"rankings_p2b_{level}.jsonl"
        save_rankings(records, rank_path)

        metrics = evaluate_ranking_records(records, split="test")
        (cache_dir / f"metrics_p2b_{level}.json").write_text(
            json.dumps(
                {
                    "pipeline": "p2b_vlm_ocr",
                    "model": model_name,
                    "level": level,
                    "ocr_stats": stats_by_level[level],
                    "retrieval_timing": ret_timing,
                    "metrics_test": metrics,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"[P2b Retrieval {level}] -> {rank_path}")


if __name__ == "__main__":
    main()
