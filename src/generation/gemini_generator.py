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
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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


def _call_with_retry(fn: Any, max_retries: int = 8, base_delay: float = 2.0) -> Any:
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            msg = str(exc)
            m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", msg, re.I) or re.search(
                r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s", msg, re.I
            )
            if m:
                wait = float(m.group(1)) + random.uniform(1.0, 3.0)
            else:
                wait = min(65.0, base_delay * (2**attempt)) + random.uniform(0.5, 2.0)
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
    elif pipeline == "p2b":
        p = cache_dir / "vlm_ocr_p2b" / level / f"{image_id}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("text", "")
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
    model_name = gen_cfg.get("api_model", gen_cfg.get("model", "gemini-2.5-flash"))
    top_k_ctx = int(gen_cfg.get("top_k_context", 3))
    temperature = float(gen_cfg.get("temperature", 0.0))
    max_tokens = int(gen_cfg.get("max_output_tokens", 256))
    anls_thr = float(cfg["evaluation"].get("anls_threshold", 0.5))
    judge_model = cfg["evaluation"].get("judge_model", model_name)

    rank_path = cache_dir / f"rankings_{pipeline}_{level}.jsonl"
    if not rank_path.exists():
        print(f"[SKIP] Missing rankings file: {rank_path}")
        return []

    rankings = [r for r in load_rankings(rank_path) if r.get("split", "test") == "test"]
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
                context_mode == "native" and pipeline in ("p1", "p2", "p2b")
            )
            use_img = (context_mode == "image") or (
                context_mode == "native" and pipeline in ("p3", "p4", "p4_adaptive")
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

    def _write_mode_csv(records: list[dict[str, Any]], out_csv: Path) -> None:
        if not records:
            return
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for rec in records:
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
            tot_in = sum(int(x.get("prompt_tokens", 0)) for x in items)
            tot_out = sum(int(x.get("output_tokens", 0)) for x in items)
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
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[DONE] Saved QA summary -> {out_csv}")

    has_modes = any("context_mode" in r for r in all_records)
    if has_modes:
        native_recs = [r for r in all_records if r.get("context_mode", "native") == "native"]
        image_recs = [r for r in all_records if r.get("context_mode") == "image"]
        _write_mode_csv(native_recs or all_records, results_dir / "main_results.csv")
        if image_recs:
            _write_mode_csv(image_recs, results_dir / "main_results_image_judged.csv")
    else:
        _write_mode_csv(all_records, results_dir / "main_results.csv")

    # Export 100 stratified samples for two-rater human agreement check (Cohen's kappa)
    vi_items = [r for r in all_records if r["language"] == "vi"]
    rng = random.Random(seed)
    rng.shuffle(vi_items)
    sample_100 = vi_items[:100]
    if sample_100:
        human_csv = results_dir / "human_eval_100_samples.csv"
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
            "human_rater1_1_5",
            "human_rater2_1_5",
            "error_category",
        ]
        with open(human_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in sample_100:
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
                        "human_rater1_1_5": "",
                        "human_rater2_1_5": "",
                        "error_category": "",
                    }
                )
        print(f"[DONE] Saved 100 two-rater human-audit samples -> {human_csv}")


def judge_external_outputs(
    client: Any,
    cfg: dict[str, Any],
    input_dir: Path,
    out_dir: Path,
    workers: int = 5,
    languages: set[str] | None = None,
    rpm: float | None = None,
) -> list[dict[str, Any]]:
    """Cross-family LLM-as-a-Judge: grade open-source Qwen2.5-VL outputs using Gemini."""
    from google.genai import types

    judge_model = cfg["evaluation"].get("judge_model", "gemini-2.5-flash")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_judged: list[dict[str, Any]] = []
    max_workers = max(1, int(workers))

    # Thread-safe RPM pacing to respect Free Tier limits cleanly without 429 storms
    min_interval = (60.0 / float(rpm)) if (rpm and rpm > 0) else 0.0
    rate_lock = threading.Lock()
    next_call_ts = [0.0]

    def _pace_request() -> None:
        if min_interval <= 0.0:
            return
        with rate_lock:
            now = time.monotonic()
            wait = next_call_ts[0] - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            next_call_ts[0] = now + min_interval

    # Preload deterministic exact-match judge cache across already-judged files:
    # (qid, ground_truth, prediction) -> (judge_score, judge_reason)
    dedup_lock = threading.Lock()
    dedup_cache: dict[tuple[str, str, str], tuple[int, str]] = {}
    for prev_file in sorted(out_dir.glob("*.jsonl")):
        for line in prev_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("judge_score") is not None:
                k = (str(r["qid"]), str(r["ground_truth"]), str(r["prediction"]))
                dedup_cache[k] = (int(r["judge_score"]), str(r.get("judge_reason", "")))

    # Process native files before severe image-ablation files
    src_files = sorted(
        input_dir.glob("*.jsonl"),
        key=lambda p: (0 if p.stem.endswith("_native") else 1, p.name),
    )

    for src_file in src_files:
        dst_file = out_dir / src_file.name
        existing: dict[str, dict[str, Any]] = {}
        if dst_file.exists():
            for line in dst_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    existing[r["qid"]] = r

        rows = [json.loads(l) for l in src_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if languages:
            rows = [r for r in rows if r.get("language") in languages]

        pending: list[dict[str, Any]] = []
        reused = 0
        for rec in rows:
            if rec["qid"] in existing and existing[rec["qid"]].get("judge_score") is not None:
                all_judged.append(existing[rec["qid"]])
                continue
            k = (str(rec["qid"]), str(rec["ground_truth"]), str(rec["prediction"]))
            if k in dedup_cache:
                sc, rsn = dedup_cache[k]
                rec["judge_score"] = sc
                rec["judge_reason"] = rsn
                with open(dst_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                all_judged.append(rec)
                reused += 1
            else:
                pending.append(rec)

        if reused:
            print(f"[CACHE] Reused {reused} exact (qid,gt,pred) judge scores for {src_file.stem}")
        if not pending:
            continue

        file_lock = threading.Lock()

        def _grade_one(rec: dict[str, Any]) -> dict[str, Any]:
            k = (str(rec["qid"]), str(rec["ground_truth"]), str(rec["prediction"]))
            with dedup_lock:
                hit = dedup_cache.get(k)
            if hit is not None:
                rec["judge_score"], rec["judge_reason"] = hit
            else:
                jp = JUDGE_PROMPT_TEMPLATE.format(
                    question=rec["question"],
                    ground_truth=rec["ground_truth"],
                    prediction=rec["prediction"],
                )

                def _do_call() -> Any:
                    _pace_request()
                    return client.models.generate_content(
                        model=judge_model,
                        contents=jp,
                        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=160),
                    )

                j_resp = _call_with_retry(_do_call)
                j_txt = (j_resp.text or "").strip()
                m = re.search(r"\{.*\}", j_txt, re.S)
                if m:
                    try:
                        parsed = json.loads(m.group(0))
                        rec["judge_score"] = int(parsed.get("score", 0))
                        rec["judge_reason"] = str(parsed.get("reason", ""))
                    except Exception:
                        rec["judge_score"] = None
                if rec.get("judge_score") is not None:
                    with dedup_lock:
                        dedup_cache[k] = (int(rec["judge_score"]), str(rec.get("judge_reason", "")))
            with file_lock:
                with open(dst_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_grade_one, rec) for rec in pending]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Cross-family Judge [{src_file.stem}] (w={max_workers})",
            ):
                all_judged.append(fut.result())

    return all_judged


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gemini 2.5 Flash Generator & Cross-Family Judge.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=None,
        help="Pipelines to evaluate (defaults to config generation.qa_pipelines).",
    )
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument(
        "--context-mode",
        choices=["image", "text", "native"],
        default="native",
        help="image=fair VLM isolation; native=P1/P2/P2b text, P3/P4 image.",
    )
    parser.add_argument("--judge", action="store_true", help="Also run LLM-as-a-Judge.")
    parser.add_argument(
        "--judge-open-outputs",
        action="store_true",
        help="Cross-family mode: judge cached Qwen2.5-VL outputs under artifacts_cache/qa_outputs_open/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Concurrent workers for --judge-open-outputs (default from config, 5).",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=None,
        help="Optional language filter for --judge-open-outputs (e.g. --languages vi).",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Optional max requests per minute pacing (e.g. 14 for Free Tier 15 RPM).",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    client = _get_genai_client()

    if args.judge_open_outputs:
        cache_dir = Path(cfg["paths"]["cache_dir"])
        workers = args.workers or int(cfg["generation"].get("judge_workers", 5))
        langs = set(args.languages) if args.languages else None
        judged = judge_external_outputs(
            client,
            cfg,
            cache_dir / "qa_outputs_open",
            cache_dir / "qa_outputs_open_judged",
            workers=workers,
            languages=langs,
            rpm=args.rpm,
        )
        export_main_results(
            judged, Path(cfg["paths"]["results_dir"]), seed=int(cfg.get("seed", 42))
        )
        return

    pipelines = args.pipelines or cfg["generation"].get(
        "qa_pipelines", ["p1", "p2b", "p3", "p4_adaptive"]
    )
    corpus_by_id = {r["image_id"]: r for r in load_corpus(cfg["paths"]["corpus_file"])}
    qa_by_qid = {q["qid"]: q for q in load_qa(cfg["paths"]["qa_file"])}

    all_records: list[dict[str, Any]] = []
    for p in pipelines:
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
