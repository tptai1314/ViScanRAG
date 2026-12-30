"""Q1 Component: Fine-tune lightweight QLoRA Qwen2.5-VL-3B reader on degraded VI Dev pairs
and evaluate Severe End-to-End QA ANLS across P3, F-Z, sup_only, and AnchorPatch.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from tqdm import tqdm

from src.eval.qa_metrics import anls_score
from src.eval.retrieval_metrics import paired_bootstrap_pvalue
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


def _load_resized(img_path: Path, max_side: int) -> Image.Image:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, float(max_side) / max(1, max(w, h)))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        return rgb


def train_reader_qlora(
    cfg: dict[str, Any],
    corpus_by_id: dict[str, dict[str, Any]],
    qa_rows: list[dict[str, Any]],
    out_dir: Path,
    epochs: int = 3,
    lr: float = 1e-4,
    grad_accum: int = 8,
    max_side: int = 512,
    seed: int = 42,
) -> Path:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if (out_dir / "adapter_config.json").exists():
        print(f"[SKIP] Reader QLoRA adapter already exists at {out_dir}")
        return out_dir

    random.seed(seed)
    torch.manual_seed(seed)
    pages_dir = Path(cfg["paths"]["pages_dir"])
    dev_vi = [
        q
        for q in qa_rows
        if q.get("split") == "dev"
        and q.get("language") == "vi"
        and str(q.get("answer", "")).strip()
        and q.get("evidence_images")
    ]
    print(f"[Reader Train] {len(dev_vi)} VI Dev QA pairs, epochs={epochs}, lr={lr}")

    model_name = cfg["generation"].get("open_model", "Qwen/Qwen2.5-VL-3B-Instruct")
    model, processor = load_qwen25_vl(model_name, load_in_4bit=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.train()

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
        )

    total_opt_steps = max(1, (len(dev_vi) * epochs) // grad_accum)
    warmup = max(1, int(0.1 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1, total_opt_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    levels = ["clean", "mild", "severe"]
    probs = [0.2, 0.4, 0.4]
    opt_step = 0
    optimizer.zero_grad(set_to_none=True)
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        rng = random.Random(seed + ep * 1009)
        order = list(dev_vi)
        rng.shuffle(order)
        losses: list[float] = []
        pbar = tqdm(order, desc=f"Reader QLoRA Ep {ep}/{epochs}")
        for idx, q in enumerate(pbar, start=1):
            lvl = rng.choices(levels, weights=probs, k=1)[0]
            gold_id = q["evidence_images"][0]
            img = _load_resized(resolve_image_path(corpus_by_id[gold_id], pages_dir, lvl), max_side)

            user_content = [
                {"type": "text", "text": QA_PROMPT},
                {"type": "image", "image": img},
                {"type": "text", "text": f"Question: {q['question']}\nAnswer:"},
            ]
            prompt_msgs = [{"role": "user", "content": user_content}]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": str(q["answer"]).strip()}]}]

            prompt_txt = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_txt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

            prompt_inputs = processor(text=[prompt_txt], images=[img], return_tensors="pt")
            full_inputs = processor(text=[full_txt], images=[img], return_tensors="pt")
            prompt_len = int(prompt_inputs["input_ids"].shape[1])
            del prompt_inputs

            full_inputs = {k: v.to(model.device) for k, v in full_inputs.items()}
            labels = full_inputs["input_ids"].clone()
            labels[:, :prompt_len] = -100

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**full_inputs, labels=labels)
                loss = out.loss / float(grad_accum)
            loss.backward()
            losses.append(float(out.loss.detach().cpu()))
            del full_inputs, labels, out

            if idx % grad_accum == 0 or idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                pbar.set_postfix(loss=f"{losses[-1]:.3f}", step=opt_step)
                if opt_step % 8 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        mean_l = sum(losses) / max(1, len(losses))
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        history.append({"epoch": ep, "opt_step": opt_step, "mean_loss": round(mean_l, 4), "peak_vram_mb": peak_mb})
        print(f"[Reader Ep {ep}] mean_loss={mean_l:.4f} peak_vram={peak_mb}MB elapsed={(time.perf_counter()-t_start)/60:.2f}m")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    (out_dir / "train_summary.json").write_text(json.dumps({"history": history, "seed": seed, "epochs": epochs, "lr": lr}, indent=2), encoding="utf-8")

    del model, processor, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_dir


def eval_adapted_reader(
    cfg: dict[str, Any],
    corpus_by_id: dict[str, dict[str, Any]],
    qa_by_qid: dict[str, dict[str, Any]],
    adapter_dir: Path,
    tags: list[str],
    level: str = "severe",
    batch_size: int = 2,
) -> None:
    from peft import PeftModel

    cache_dir = Path(cfg["paths"]["cache_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    top_k_ctx = int(cfg["generation"].get("top_k_context", 3))
    max_new_tokens = int(cfg["generation"].get("max_output_tokens", 64))
    open_max_side = int(cfg["generation"].get("open_max_side", 768))
    anls_thr = float(cfg["evaluation"].get("anls_threshold", 0.5))

    out_dir = cache_dir / "qa_outputs_adapted_reader"
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_cache_file = out_dir / "exact_top3_cache.jsonl"
    shared_cache: dict[str, dict[str, Any]] = {}
    if shared_cache_file.exists():
        for line in shared_cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                shared_cache[rec["key"]] = rec

    model_name = cfg["generation"].get("open_model", "Qwen/Qwen2.5-VL-3B-Instruct")
    base_model, processor = load_qwen25_vl(model_name, load_in_4bit=True)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    def _gen_batch(items: list[tuple[str, list[str], dict[str, Any]]]) -> list[tuple[str, float]]:
        prompts: list[str] = []
        all_imgs: list[Image.Image] = []
        for qid, top_ids, qa in items:
            content: list[dict[str, Any]] = [{"type": "text", "text": QA_PROMPT}]
            for iid in top_ids:
                im = _load_resized(resolve_image_path(corpus_by_id[iid], pages_dir, level), open_max_side)
                all_imgs.append(im)
                content.append({"type": "image", "image": im})
            content.append({"type": "text", "text": f"Question: {qa['question']}\nAnswer:"})
            prompts.append(processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
        t0 = time.perf_counter()
        try:
            inputs = processor(text=prompts, images=all_imgs, padding=True, return_tensors="pt").to(model.device)
            in_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            trimmed = gen_ids[:, in_len:]
            preds = [p.strip() for p in processor.batch_decode(trimmed, skip_special_tokens=True)]
            lat_ms = round((time.perf_counter() - t0) * 1000.0 / max(1, len(items)), 2)
            del inputs, gen_ids
            return [(p, lat_ms) for p in preds]
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(items) > 1:
                torch.cuda.empty_cache()
                mid = len(items) // 2
                return _gen_batch(items[:mid]) + _gen_batch(items[mid:])
            raise

    summary_rows: list[dict[str, Any]] = []
    scores_by_tag: dict[str, dict[str, float]] = {}

    for tag in tags:
        rank_path = cache_dir / f"rankings_{tag}_{level}.jsonl"
        rankings = [
            r for r in load_rankings(rank_path)
            if r.get("split", "test") == "test" and qa_by_qid[r["qid"]].get("language") == "vi"
        ]
        out_jsonl = out_dir / f"{tag}_{level}_image.jsonl"
        existing: dict[str, dict[str, Any]] = {}
        if out_jsonl.exists():
            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["qid"]] = rec

        pending: list[tuple[str, list[str], dict[str, Any], str]] = []
        results: list[dict[str, Any]] = []
        for r in rankings:
            qid = r["qid"]
            if qid in existing:
                results.append(existing[qid])
                continue
            qa = qa_by_qid[qid]
            top_ids = [it["image_id"] for it in r["results"][:top_k_ctx]]
            ckey = f"{level}|{qid}|{'|'.join(top_ids)}"
            if ckey in shared_cache:
                pred = shared_cache[ckey]["prediction"]
                lat_ms = shared_cache[ckey]["gen_latency_ms"]
                rec = {
                    "qid": qid, "tag": tag, "level": level, "language": "vi",
                    "source_dataset": qa["source_dataset"],
                    "question": qa["question"], "ground_truth": qa["answer"],
                    "prediction": pred, "retrieved_top_k": top_ids,
                    "evidence_images": qa["evidence_images"],
                    "hit_in_context": any(e in top_ids for e in qa["evidence_images"]),
                    "anls": round(anls_score(pred, qa["answer"], threshold=anls_thr), 4),
                    "gen_latency_ms": lat_ms,
                }
                results.append(rec)
                with open(out_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                pending.append((qid, top_ids, qa, ckey))

        if pending:
            for start in tqdm(range(0, len(pending), batch_size), desc=f"AdaptedReader [{tag}|{level}]"):
                sub = pending[start : start + batch_size]
                outs = _gen_batch([(x[0], x[1], x[2]) for x in sub])
                with open(out_jsonl, "a", encoding="utf-8") as f, open(shared_cache_file, "a", encoding="utf-8") as cf:
                    for (qid, top_ids, qa, ckey), (pred, lat_ms) in zip(sub, outs):
                        rec = {
                            "qid": qid, "tag": tag, "level": level, "language": "vi",
                            "source_dataset": qa["source_dataset"],
                            "question": qa["question"], "ground_truth": qa["answer"],
                            "prediction": pred, "retrieved_top_k": top_ids,
                            "evidence_images": qa["evidence_images"],
                            "hit_in_context": any(e in top_ids for e in qa["evidence_images"]),
                            "anls": round(anls_score(pred, qa["answer"], threshold=anls_thr), 4),
                            "gen_latency_ms": lat_ms,
                        }
                        results.append(rec)
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        shared_cache[ckey] = {"key": ckey, "prediction": pred, "gen_latency_ms": lat_ms}
                        cf.write(json.dumps(shared_cache[ckey], ensure_ascii=False) + "\n")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        dedup = {r["qid"]: r for r in results}
        scores_by_tag[tag] = {q: float(v["anls"]) for q, v in dedup.items()}
        vals = list(dedup.values())
        hit3 = 100.0 * sum(1 for x in vals if x["hit_in_context"]) / len(vals)
        mean_anls = 100.0 * sum(float(x["anls"]) for x in vals) / len(vals)
        mean_ms = sum(float(x["gen_latency_ms"]) for x in vals) / len(vals)
        summary_rows.append({
            "tag": tag, "level": level, "n": len(vals),
            "hit3_pct": round(hit3, 2), "anls_pct": round(mean_anls, 2),
            "gen_ms": round(mean_ms, 1),
        })
        print(f"[AdaptedReader | {tag} | {level}] Hit@3={hit3:.2f}% | ANLS={mean_anls:.2f}% | gen_ms={mean_ms:.1f}")

    # Add paired bootstrap p-value vs p3
    if "p3" in scores_by_tag:
        qids = sorted(scores_by_tag["p3"].keys())
        base_s = [scores_by_tag["p3"][q] for q in qids]
        for row in summary_rows:
            t = row["tag"]
            if t == "p3":
                row["delta_vs_p3"] = 0.0
                row["p_vs_p3"] = ""
            else:
                cur_s = [scores_by_tag[t][q] for q in qids]
                row["delta_vs_p3"] = round(100.0 * (sum(cur_s) - sum(base_s)) / len(qids), 2)
                row["p_vs_p3"] = round(paired_bootstrap_pvalue(cur_s, base_s, num_resamples=5000, seed=42), 5)

    out_csv = results_dir / "q1_adapted_reader_severe_qa.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[DONE] Saved adapted reader Severe QA summary -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--tags", nargs="+", default=["p3", "combsum_zscore", "p3_sup_only_u0_lr15_best", "p3_cons_only_doc3750_e1"])
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    corpus_by_id = {r["image_id"]: r for r in load_corpus(cfg["paths"]["corpus_file"])}
    qa_rows = load_qa(cfg["paths"]["qa_file"])
    qa_by_qid = {q["qid"]: q for q in qa_rows}
    adapter_dir = Path(cfg["paths"]["cache_dir"]) / "reader_qlora_3b_degraded"

    train_reader_qlora(cfg, corpus_by_id, qa_rows, adapter_dir, epochs=args.epochs, lr=args.lr)
    eval_adapted_reader(cfg, corpus_by_id, qa_by_qid, adapter_dir, tags=args.tags, level="severe", batch_size=args.batch_size)


if __name__ == "__main__":
    main()
