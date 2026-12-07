"""Fixed Generator & LLM-as-a-Judge Evaluator using Gemini 2.5 Flash API.

Reads top-k retrieved pages from any pipeline ranking file (`rankings_{p}_{level}.jsonl`),
generates concise grounded answers using a fixed `gemini-2.5-flash` generator, computes
ANLS, and optionally scores answers with anonymized LLM-as-a-Judge (1-5).

Requires environment variable:
    GEMINI_API_KEY=<your_api_key>

Usage:
    python -m src.generation.gemini_generator --config configs/experiment.yaml --pipelines p1 p2 p3 p4 --levels clean mild severe
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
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

QA_SYSTEM_PROMPT = (
    "You are a precise document question-answering assistant. "
    "Answer the user's question strictly using the provided retrieved document context. "
    "Respond concisely with only the exact answer phrase (in the same language as the question). "
    "If the answer is not present in the provided context, output: UNANSWERABLE."
)

JUDGE_PROMPT_TEMPLATE = """You are an impartial evaluator grading a RAG system's answer against a ground-truth reference.
Question: {question}
Ground Truth Answer: {ground_truth}
Predicted Answer: {prediction}

Score the Predicted Answer from 1 to 5:
1 = Completely incorrect, hallucinated, or UNANSWERABLE when answer exists
2 = Partially related but wrong key entity/value
3 = Partially correct (e.g., missing part of a multi-part answer or minor factual error)
4 = Substantially correct with minor formatting or diacritic difference
5 = Exact or semantically equivalent match to the Ground Truth

Return ONLY a JSON object with keys "score" (integer 1-5) and "reason" (brief 1-sentence rationale)."""


def _get_genai_client() -> Any:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY before running gemini_generator."
        )
    from google import genai

    return genai.Client(api_key=api_key)


def _call_with_retry(fn: Any, max_retries: int = 5, base_delay: float = 2.0) -> Any:
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait = base_delay * (2**attempt) + random.uniform(0.0, 1.0)
            print(f"[WARN] API error ({exc}); retrying in {wait:.1f}s...")
            time.sleep(wait)


def _load_cached_text(cache_dir: Path, pipeline: str, level: str, image_id: str) -> str:
    if pipeline == "p1":
        p = cache_dir / "ocr_p1" / level / f"{image_id}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("text", "")
    elif pipeline in ("p2", "p4"):
        p = cache_dir / "md_p2" / level / f"{image_id}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("markdown", "")
    return ""


def generate_for_pipeline(
    client: Any,
    cfg: dict[str, Any],
    corpus_by_id: dict[str, dict[str, Any]],
    qa_by_qid: dict[str, dict[str, Any]],
    pipeline: str,
    level: str,
    context_mode: str = "image",
    run_judge: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    from google.genai import types

    cache_dir = Path(cfg["paths"]["cache_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    gen_cfg = cfg["generation"]
    model_name = gen_cfg["model"]
    top_k_ctx = int(gen_cfg.get("top_k_context", 3))
    temperature = float(gen_cfg.get("temperature", 0.0))
    max_tokens = int(gen_cfg.get("max_output_tokens", 512))
    anls_thr = float(cfg["evaluation"].get("anls_threshold", 0.5))
    judge_model = cfg["evaluation"].get("judge_model", model_name)

    rank_path = cache_dir / f"rankings_{pipeline}_{level}.jsonl"
    if not rank_path.exists():
        print(f"[SKIP] Missing rankings file: {rank_path}")
        return []

    rankings = load_rankings(rank_path)
    if limit:
        rankings = rankings[:limit]

    out_dir = cache_dir / "qa_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{pipeline}_{level}_{context_mode}.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["qid"]] = rec

    results: list[dict[str, Any]] = []
    for r in tqdm(rankings, desc=f"Gemini QA [{pipeline}/{level}]"):
        qid = r["qid"]
        if qid in existing and (not run_judge or existing[qid].get("judge_score") is not None):
            results.append(existing[qid])
            continue

        qa = qa_by_qid[qid]
        top_ids = [item["image_id"] for item in r["results"][:top_k_ctx]]

        # Build multimodal or text contents
        contents: list[Any] = [QA_SYSTEM_PROMPT]
        for idx, iid in enumerate(top_ids, start=1):
            use_text = (context_mode == "text") or (
                context_mode == "native" and pipeline in ("p1", "p2")
            )
            use_img = (context_mode == "image") or (
                context_mode == "native" and pipeline in ("p3", "p4")
            )
            if use_text:
                txt = _load_cached_text(cache_dir, pipeline, level, iid)
                contents.append(f"[Document {idx} ({iid})]\n{txt[:4000]}")
            if use_img:
                img_path = resolve_image_path(corpus_by_id[iid], pages_dir, level)
                with Image.open(img_path) as im:
                    contents.append(im.convert("RGB").copy())
        contents.append(f"Question: {qa['question']}\nAnswer:")

        t0 = time.perf_counter()
        resp = _call_with_retry(
            lambda: client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature, max_output_tokens=max_tokens
                ),
            )
        )
        gen_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pred_text = (resp.text or "").strip()
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

        anls = round(anls_score(pred_text, qa["answer"], threshold=anls_thr), 4)
        judge_score: int | None = None
        judge_reason = ""

        if run_judge:
            jp = JUDGE_PROMPT_TEMPLATE.format(
                question=qa["question"],
                ground_truth=qa["answer"],
                prediction=pred_text,
            )
            j_resp = _call_with_retry(
                lambda: client.models.generate_content(
                    model=judge_model,
                    contents=jp,
                    config=types.GenerateContentConfig(
                        temperature=0.0, max_output_tokens=160
                    ),
                )
            )
            j_txt = (j_resp.text or "").strip()
            m = re.search(r"\{.*\}", j_txt, re.S)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    judge_score = int(parsed.get("score", 0))
                    judge_reason = str(parsed.get("reason", ""))
                except Exception:
                    pass

        record = {
            "qid": qid,
            "pipeline": pipeline,
            "level": level,
            "context_mode": context_mode,
            "source_dataset": qa["source_dataset"],
            "language": qa["language"],
            "question": qa["question"],
            "ground_truth": qa["answer"],
            "prediction": pred_text,
            "retrieved_top_k": top_ids,
            "evidence_images": qa["evidence_images"],
            "hit_in_context": any(e in top_ids for e in qa["evidence_images"]),
            "anls": anls,
            "judge_score": judge_score,
            "judge_reason": judge_reason,
            "prompt_tokens": in_tok,
            "output_tokens": out_tok,
            "gen_latency_ms": gen_latency_ms,
        }
        results.append(record)
        existing[qid] = record
        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return results


def export_main_results(
    all_records: list[dict[str, Any]], results_dir: Path, seed: int = 42
) -> None:
    if not all_records:
        return
    results_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rec in all_records:
        key = (rec["pipeline"], rec["level"], rec["language"])
        grouped.setdefault(key, []).append(rec)

    rows: list[dict[str, Any]] = []
    for (p, lvl, lang), items in sorted(grouped.items()):
        n = len(items)
        mean_anls = round(sum(x["anls"] for x in items) / n, 4)
        judged = [x["judge_score"] for x in items if x.get("judge_score") is not None]
        mean_judge = round(sum(judged) / len(judged), 4) if judged else ""
        hit_ctx = round(sum(1 for x in items if x["hit_in_context"]) / n, 4)
        avg_lat = round(sum(x["gen_latency_ms"] for x in items) / n, 2)
        tot_in = sum(x["prompt_tokens"] for x in items)
        tot_out = sum(x["output_tokens"] for x in items)
        rows.append(
            {
                "pipeline": p,
                "level": lvl,
                "language": lang,
                "num_queries": n,
                "hit_in_top3": hit_ctx,
                "mean_anls": mean_anls,
                "mean_judge_1_5": mean_judge,
                "avg_gen_latency_ms": avg_lat,
                "total_prompt_tokens": tot_in,
                "total_output_tokens": tot_out,
            }
        )

    out_csv = results_dir / "main_results.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] Saved QA summary -> {out_csv}")

    # Export 30 stratified samples for human agreement check
    vi_items = [r for r in all_records if r["language"] == "vi"]
    rng = random.Random(seed)
    rng.shuffle(vi_items)
    sample_30 = vi_items[:30]
    if sample_30:
        human_csv = results_dir / "human_eval_30_samples.csv"
        fields = [
            "qid",
            "pipeline",
            "level",
            "source_dataset",
            "question",
            "ground_truth",
            "prediction",
            "anls",
            "judge_score",
            "human_score_1_5",
            "error_category",
        ]
        with open(human_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in sample_30:
                writer.writerow(
                    {
                        "qid": r["qid"],
                        "pipeline": r["pipeline"],
                        "level": r["level"],
                        "source_dataset": r["source_dataset"],
                        "question": r["question"],
                        "ground_truth": r["ground_truth"],
                        "prediction": r["prediction"],
                        "anls": r["anls"],
                        "judge_score": r.get("judge_score", ""),
                        "human_score_1_5": "",
                        "error_category": "",
                    }
                )
        print(f"[DONE] Saved 30 human-audit samples -> {human_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gemini 2.5 Flash Generator & Judge.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--pipelines", nargs="+", default=["p1", "p2", "p3", "p4"])
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument(
        "--context-mode",
        choices=["image", "text", "native"],
        default="image",
        help="image=fair VLM isolation (pass top-k page images); native=P1/P2 text, P3/P4 image.",
    )
    parser.add_argument("--judge", action="store_true", help="Also run LLM-as-a-Judge.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    corpus_by_id = {r["image_id"]: r for r in load_corpus(cfg["paths"]["corpus_file"])}
    qa_by_qid = {q["qid"]: q for q in load_qa(cfg["paths"]["qa_file"])}
    client = _get_genai_client()

    all_records: list[dict[str, Any]] = []
    for p in args.pipelines:
        for lvl in args.levels:
            recs = generate_for_pipeline(
                client=client,
                cfg=cfg,
                corpus_by_id=corpus_by_id,
                qa_by_qid=qa_by_qid,
                pipeline=p,
                level=lvl,
                context_mode=args.context_mode,
                run_judge=args.judge,
                limit=args.limit,
            )
            all_records.extend(recs)

    export_main_results(
        all_records, Path(cfg["paths"]["results_dir"]), seed=int(cfg.get("seed", 42))
    )


if __name__ == "__main__":
    main()
