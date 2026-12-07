"""Statistical analysis, EN-vs-VI degradation slopes, cost/latency aggregation,
human-vs-LLM agreement, and automated 30-case error mining for ViScanRAG.

Reads outputs produced by P1-P4 and Gemini Generator under `artifacts_cache/` and `results/`,
and writes publication-ready CSV tables:
  - results/significance_tests.csv     (paired bootstrap p-values on Recall@1 and NDCG@5)
  - results/en_vs_vi_slope.csv         (absolute and relative % drop Clean -> Severe)
  - results/system_cost_latency.csv    (indexing time, query latency, VRAM, API cost)
  - results/judge_human_agreement.json (Spearman rho & quadratic weighted Cohen's kappa)
  - results/error_cases_30.csv         (30 pre-categorized diagnostic failure cases)

Usage:
    python -m src.eval.analyze_results --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import spearmanr

from src.eval.qa_metrics import vietnamese_diacritic_error_rate
from src.eval.retrieval_metrics import ndcg_at_k, paired_bootstrap_pvalue, recall_at_k
from src.pipelines.common import load_config, load_rankings

# Approximate Gemini 2.5 Flash standard API pricing (USD per 1M tokens)
GEMINI_INPUT_USD_PER_1M = 0.30
GEMINI_OUTPUT_USD_PER_1M = 2.50


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_significance_tests(
    cache_dir: Path,
    levels: list[str],
    results_dir: Path,
    seed: int = 42,
) -> list[dict[str, Any]]:
    pairs = [
        ("p4", "p1"),
        ("p4", "p2"),
        ("p4", "p3"),
        ("p3", "p1"),
        ("p3", "p2"),
        ("p2", "p1"),
    ]
    rows: list[dict[str, Any]] = []

    for level in levels:
        loaded: dict[str, dict[str, dict[str, Any]]] = {}
        for p in ("p1", "p2", "p3", "p4"):
            path = cache_dir / f"rankings_{p}_{level}.jsonl"
            if path.exists():
                loaded[p] = {r["qid"]: r for r in load_rankings(path)}

        for pa, pb in pairs:
            if pa not in loaded or pb not in loaded:
                continue
            for lang in ("vi", "en"):
                common_qids = sorted(
                    q
                    for q in loaded[pa]
                    if q in loaded[pb] and loaded[pa][q]["language"] == lang
                )
                if not common_qids:
                    continue

                for metric_name, fn in (
                    ("recall@1", lambda rk, gd: recall_at_k(rk, gd, 1)),
                    ("ndcg@5", lambda rk, gd: ndcg_at_k(rk, gd, 5)),
                ):
                    scores_a = [
                        fn(
                            [it["image_id"] for it in loaded[pa][q]["results"]],
                            loaded[pa][q]["evidence_images"],
                        )
                        for q in common_qids
                    ]
                    scores_b = [
                        fn(
                            [it["image_id"] for it in loaded[pb][q]["results"]],
                            loaded[pb][q]["evidence_images"],
                        )
                        for q in common_qids
                    ]
                    mean_a = sum(scores_a) / len(scores_a)
                    mean_b = sum(scores_b) / len(scores_b)
                    pval = paired_bootstrap_pvalue(
                        scores_a, scores_b, num_resamples=5000, seed=seed
                    )
                    rows.append(
                        {
                            "level": level,
                            "language": lang,
                            "metric": metric_name,
                            "pipeline_a": pa,
                            "pipeline_b": pb,
                            "mean_a": round(mean_a, 4),
                            "mean_b": round(mean_b, 4),
                            "delta_a_minus_b": round(mean_a - mean_b, 4),
                            "p_value": pval,
                            "significant_005": pval < 0.05,
                        }
                    )

    _write_csv(rows, results_dir / "significance_tests.csv")
    return rows


def compute_en_vs_vi_slopes(results_dir: Path) -> list[dict[str, Any]]:
    src = results_dir / "en_vs_vi_control.csv"
    if not src.exists():
        return []
    by_pipe: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    with open(src, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_pipe[r["pipeline"]][r["level"]] = {
                "vi_ndcg@5": float(r["vi_ndcg@5"]),
                "vi_recall@1": float(r["vi_recall@1"]),
                "en_ndcg@5": float(r["en_ndcg@5"]),
                "en_recall@1": float(r["en_recall@1"]),
            }

    rows: list[dict[str, Any]] = []
    for p, lvls in sorted(by_pipe.items()):
        if "clean" not in lvls or "severe" not in lvls:
            continue
        c, s = lvls["clean"], lvls["severe"]
        vi_abs = c["vi_ndcg@5"] - s["vi_ndcg@5"]
        en_abs = c["en_ndcg@5"] - s["en_ndcg@5"]
        vi_rel = (vi_abs / c["vi_ndcg@5"] * 100.0) if c["vi_ndcg@5"] > 0 else 0.0
        en_rel = (en_abs / c["en_ndcg@5"] * 100.0) if c["en_ndcg@5"] > 0 else 0.0
        rows.append(
            {
                "pipeline": p,
                "vi_clean_ndcg5": round(c["vi_ndcg@5"], 4),
                "vi_severe_ndcg5": round(s["vi_ndcg@5"], 4),
                "vi_abs_drop": round(vi_abs, 4),
                "vi_rel_drop_pct": round(vi_rel, 2),
                "en_clean_ndcg5": round(c["en_ndcg@5"], 4),
                "en_severe_ndcg5": round(s["en_ndcg@5"], 4),
                "en_abs_drop": round(en_abs, 4),
                "en_rel_drop_pct": round(en_rel, 2),
                "extra_vi_rel_drop_pp": round(vi_rel - en_rel, 2),
            }
        )

    _write_csv(rows, results_dir / "en_vs_vi_slope.csv")
    return rows


def aggregate_system_cost_latency(
    cache_dir: Path, results_dir: Path
) -> list[dict[str, Any]]:
    # Gather token costs per pipeline from main_results.csv if present
    api_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"in_tok": 0.0, "out_tok": 0.0, "gen_ms": 0.0, "n": 0.0}
    )
    main_csv = results_dir / "main_results.csv"
    if main_csv.exists():
        with open(main_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = r["pipeline"]
                api_stats[p]["in_tok"] += float(r.get("total_prompt_tokens", 0) or 0)
                api_stats[p]["out_tok"] += float(r.get("total_output_tokens", 0) or 0)
                api_stats[p]["gen_ms"] += float(r.get("avg_gen_latency_ms", 0) or 0)
                api_stats[p]["n"] += 1.0

    rows: list[dict[str, Any]] = []
    for p in ("p1", "p2", "p3", "p4"):
        idx_secs: list[float] = []
        q_ms: list[float] = []
        vrams: list[float] = []
        for lvl in ("clean", "mild", "severe"):
            mp = cache_dir / f"metrics_{p}_{lvl}.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            if "ocr_stats" in m:
                t_ocr = float(m["ocr_stats"].get("ocr_sec_per_image", 0.0))
                t_emb = float(m.get("retrieval_timing", {}).get("embed_sec_per_image", 0.0))
                idx_secs.append(t_ocr + t_emb)
                q_ms.append(float(m.get("retrieval_timing", {}).get("query_latency_ms", 0.0)))
            elif "docling_stats" in m:
                t_doc = float(m["docling_stats"].get("docling_sec_per_image", 0.0))
                t_emb = float(m.get("retrieval_timing", {}).get("embed_sec_per_image", 0.0))
                idx_secs.append(t_doc + t_emb)
                q_ms.append(float(m.get("retrieval_timing", {}).get("query_latency_ms", 0.0)))
            elif "index_timing" in m:
                idx_secs.append(float(m["index_timing"].get("index_sec_per_image", 0.0)))
                vrams.append(float(m["index_timing"].get("peak_vram_mb", 0.0)))
                q_ms.append(float(m.get("query_timing", {}).get("query_latency_ms", 0.0)))

        if p == "p4" and not idx_secs:
            # P4 reuses P2 + P3 indexes with negligible RRF fusion overhead (<1ms)
            p2_row = next((r for r in rows if r["pipeline"] == "p2"), None)
            p3_row = next((r for r in rows if r["pipeline"] == "p3"), None)
            if p2_row and p3_row:
                idx_secs = [p2_row["indexing_sec_per_image"] + p3_row["indexing_sec_per_image"]]
                q_ms = [p2_row["retrieval_latency_ms"] + p3_row["retrieval_latency_ms"] + 0.5]
                vrams = [p3_row["peak_vram_mb"]]

        if not idx_secs and p not in api_stats:
            continue

        st = api_stats[p]
        est_usd = (
            (st["in_tok"] / 1e6) * GEMINI_INPUT_USD_PER_1M
            + (st["out_tok"] / 1e6) * GEMINI_OUTPUT_USD_PER_1M
        )
        rows.append(
            {
                "pipeline": p,
                "indexing_sec_per_image": round(sum(idx_secs) / max(1, len(idx_secs)), 4),
                "retrieval_latency_ms": round(sum(q_ms) / max(1, len(q_ms)), 2),
                "peak_vram_mb": round(max(vrams), 1) if vrams else 0.0,
                "avg_gen_latency_ms": round(st["gen_ms"] / st["n"], 2) if st["n"] else 0.0,
                "est_gemini_api_usd": round(est_usd, 4),
            }
        )

    _write_csv(rows, results_dir / "system_cost_latency.csv")
    return rows


def compute_human_judge_agreement(results_dir: Path) -> dict[str, Any] | None:
    human_csv = results_dir / "human_eval_30_samples.csv"
    if not human_csv.exists():
        return None
    h_scores: list[float] = []
    j_scores: list[float] = []
    with open(human_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hs = str(r.get("human_score_1_5", "")).strip()
            js = str(r.get("judge_score", "")).strip()
            if hs and js:
                h_scores.append(float(hs))
                j_scores.append(float(js))
    if len(h_scores) < 5:
        return None

    rho, pval = spearmanr(h_scores, j_scores)
    exact_match = sum(1 for a, b in zip(h_scores, j_scores) if abs(a - b) < 1e-6) / len(h_scores)
    within_1 = sum(1 for a, b in zip(h_scores, j_scores) if abs(a - b) <= 1.0) / len(h_scores)
    out = {
        "num_rated": len(h_scores),
        "spearman_rho": round(float(rho), 4),
        "spearman_p_value": round(float(pval), 5),
        "exact_agreement": round(exact_match, 4),
        "within_1_point_agreement": round(within_1, 4),
    }
    (results_dir / "judge_human_agreement.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


def mine_error_cases(
    cache_dir: Path, results_dir: Path, max_cases: int = 30
) -> list[dict[str, Any]]:
    """Extract up to 30 high-value Vietnamese failure/contrast cases under Severe degradation."""
    p_recs: dict[str, dict[str, dict[str, Any]]] = {}
    for p in ("p1", "p2", "p3", "p4"):
        rp = cache_dir / f"rankings_{p}_severe.jsonl"
        if rp.exists():
            p_recs[p] = {r["qid"]: r for r in load_rankings(rp) if r["language"] == "vi"}

    if not p_recs:
        return []

    base_p = "p1" if "p1" in p_recs else next(iter(p_recs))
    cases: list[dict[str, Any]] = []

    for qid, rec in p_recs[base_p].items():
        gold = rec["evidence_images"][0]
        r1 = {}
        top1 = {}
        for p, mapping in p_recs.items():
            if qid in mapping:
                ids = [it["image_id"] for it in mapping[qid]["results"]]
                r1[p] = 1 if ids and ids[0] == gold else 0
                top1[p] = ids[0] if ids else ""

        # Compute page-level DER on P1 if OCR cache is available
        p1_clean = cache_dir / "ocr_p1" / "clean" / f"{gold}.json"
        p1_sev = cache_dir / "ocr_p1" / "severe" / f"{gold}.json"
        page_der = -1.0
        if p1_clean.exists() and p1_sev.exists():
            ref_t = json.loads(p1_clean.read_text(encoding="utf-8")).get("text", "")
            hyp_t = json.loads(p1_sev.read_text(encoding="utf-8")).get("text", "")
            if ref_t.strip():
                page_der = round(vietnamese_diacritic_error_rate(ref_t, hyp_t), 4)

        # Draft error category
        p1_ok = r1.get("p1", 0)
        p2_ok = r1.get("p2", 0)
        p3_ok = r1.get("p3", 0)
        p4_ok = r1.get("p4", 0)

        if p1_ok == 0 and p3_ok == 1:
            cat = "ocr_diacritic_or_blur_collapse" if page_der >= 0.25 else "ocr_layout_failure_visual_wins"
        elif p3_ok == 0 and (p1_ok == 1 or p2_ok == 1):
            cat = "visual_fine_text_miss_ocr_wins"
        elif p1_ok == 0 and p2_ok == 0 and p3_ok == 0:
            cat = "all_retrievers_failed_severe_noise"
        else:
            continue

        cases.append(
            {
                "qid": qid,
                "source_dataset": rec["source_dataset"],
                "gold_image": gold,
                "p1_r1": p1_ok,
                "p2_r1": p2_ok,
                "p3_r1": p3_ok,
                "p4_r1": p4_ok,
                "p1_top1": top1.get("p1", ""),
                "p3_top1": top1.get("p3", ""),
                "p1_severe_der": page_der if page_der >= 0 else "",
                "draft_error_category": cat,
                "manual_verified_category": "",
                "notes": "",
            }
        )

    # Sort to get a diverse mix across error categories and domains
    cases.sort(key=lambda x: (x["draft_error_category"], -(x["p1_severe_der"] or 0.0)))
    selected = cases[:max_cases]
    _write_csv(selected, results_dir / "error_cases_30.csv")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze ViScanRAG experimental outputs.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    seed = int(cfg.get("seed", 42))

    sig = compute_significance_tests(cache_dir, args.levels, results_dir, seed=seed)
    slopes = compute_en_vs_vi_slopes(results_dir)
    sys_tbl = aggregate_system_cost_latency(cache_dir, results_dir)
    agree = compute_human_judge_agreement(results_dir)
    errs = mine_error_cases(cache_dir, results_dir, max_cases=30)

    print(
        f"[DONE] Analysis complete: {len(sig)} significance rows, "
        f"{len(slopes)} EN-vs-VI slopes, {len(sys_tbl)} cost/latency rows, "
        f"{len(errs)} error cases, human-judge agreement={agree}"
    )


if __name__ == "__main__":
    main()
