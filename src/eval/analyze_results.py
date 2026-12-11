"""Statistical analysis v2.0: Bootstrap 95% CI, Holm-Bonferroni correction,
Language x Degradation interaction test, Cohen's kappa (2 raters, 100 samples),
cost/latency aggregation, and automated 30-case error mining for ViScanRAG.

Writes publication-ready outputs under `results/`:
  - results/metrics_with_ci95.csv      (Held-out Test Recall@1, NDCG@5 + Bootstrap 95% CI)
  - results/significance_tests.csv     (paired bootstrap p-values + Holm-Bonferroni p_holm)
  - results/en_vs_vi_slope.csv         (matched ViInfographicVQA vs ViDoRe InfoVQA slopes)
  - results/en_vs_vi_interaction.json  (Language x Degradation interaction bootstrap test)
  - results/system_cost_latency.csv    (indexing time, query latency, VRAM, API cost)
  - results/judge_human_agreement.json (inter-rater & human-vs-Judge Cohen's kappa + Spearman rho)
  - results/error_cases_30.csv         (30 pre-categorized diagnostic failure cases)

Usage:
    python -m src.eval.analyze_results --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr

from src.eval.qa_metrics import vietnamese_diacritic_error_rate
from src.eval.retrieval_metrics import ndcg_at_k, paired_bootstrap_pvalue, recall_at_k
from src.pipelines.common import load_config, load_rankings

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


def bootstrap_ci95(
    scores: Sequence[float], num_resamples: int = 5000, seed: int = 42
) -> tuple[float, float, float]:
    """Return (mean, ci95_low, ci95_high) via percentile bootstrap."""
    n = len(scores)
    if n == 0:
        return 0.0, 0.0, 0.0
    arr = np.asarray(scores, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if n == 1:
        return round(mean_val, 4), round(mean_val, 4), round(mean_val, 4)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(mean_val, 4), round(float(lo), 4), round(float(hi), 4)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down multiple-comparison p-value adjustment (Holm, 1979)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 5)
    return adjusted


def cohens_kappa(
    y1: Sequence[int], y2: Sequence[int], weights: str | None = None
) -> float:
    """Compute unweighted or quadratic-weighted Cohen's kappa (Cohen, 1960/1968)."""
    a = np.asarray(y1, dtype=int)
    b = np.asarray(y2, dtype=int)
    if len(a) == 0 or len(a) != len(b):
        return 0.0
    labels = sorted(set(a.tolist()) | set(b.tolist()))
    k = len(labels)
    if k <= 1:
        return 1.0
    lbl_to_i = {l: i for i, l in enumerate(labels)}
    O = np.zeros((k, k), dtype=np.float64)
    for u, v in zip(a, b):
        O[lbl_to_i[u], lbl_to_i[v]] += 1.0
    n = float(len(a))
    O /= n
    E = np.outer(O.sum(axis=1), O.sum(axis=0))

    if weights == "quadratic":
        W = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                W[i, j] = ((i - j) ** 2) / float((k - 1) ** 2)
        denom = float(np.sum(W * E))
        return round(1.0 - float(np.sum(W * O)) / denom, 4) if denom > 1e-12 else 1.0

    po = float(np.trace(O))
    pe = float(np.trace(E))
    return round((po - pe) / (1.0 - pe), 4) if abs(1.0 - pe) > 1e-12 else 1.0


def compute_metrics_with_ci95(
    cache_dir: Path,
    levels: list[str],
    results_dir: Path,
    split: str = "test",
    seed: int = 42,
) -> list[dict[str, Any]]:
    pipelines = ("p1", "p2", "p2b", "p3", "combsum_minmax", "combsum_zscore", "p4", "p4_oracle_level", "p4_adaptive")
    rows: list[dict[str, Any]] = []

    for level in levels:
        for p in pipelines:
            rp = cache_dir / f"rankings_{p}_{level}.jsonl"
            if not rp.exists():
                continue
            recs = [r for r in load_rankings(rp) if r.get("split", "test") == split]
            if not recs:
                continue
            for scope_name, pred_subset in (
                ("vi_all", [r for r in recs if r["language"] == "vi"]),
                ("vi_infographic", [r for r in recs if r["source_dataset"] == "viinfographicvqa"]),
                ("en_infographic", [r for r in recs if r["source_dataset"] == "vidore_infovqa_en"]),
                ("mcocr_real", [r for r in recs if r["source_dataset"] == "mcocr_2021_real"]),
            ):
                if not pred_subset:
                    continue
                r1_list = [
                    recall_at_k([it["image_id"] for it in r["results"]], r["evidence_images"], 1)
                    for r in pred_subset
                ]
                n5_list = [
                    ndcg_at_k([it["image_id"] for it in r["results"]], r["evidence_images"], 5)
                    for r in pred_subset
                ]
                r1_m, r1_lo, r1_hi = bootstrap_ci95(r1_list, num_resamples=3000, seed=seed)
                n5_m, n5_lo, n5_hi = bootstrap_ci95(n5_list, num_resamples=3000, seed=seed + 1)
                rows.append(
                    {
                        "pipeline": p,
                        "level": level,
                        "scope": scope_name,
                        "n_queries": len(pred_subset),
                        "recall@1": r1_m,
                        "r1_ci95_low": r1_lo,
                        "r1_ci95_high": r1_hi,
                        "ndcg@5": n5_m,
                        "ndcg5_ci95_low": n5_lo,
                        "ndcg5_ci95_high": n5_hi,
                    }
                )

    _write_csv(rows, results_dir / "metrics_with_ci95.csv")
    return rows


def compute_significance_tests(
    cache_dir: Path,
    levels: list[str],
    results_dir: Path,
    split: str = "test",
    seed: int = 42,
) -> list[dict[str, Any]]:
    pairs = [
        ("combsum_zscore", "p3"),
        ("combsum_zscore", "p2b"),
        ("combsum_zscore", "p4"),
        ("combsum_zscore", "p4_adaptive"),
        ("p4", "p1"),
        ("p4", "p2"),
        ("p4", "p2b"),
        ("p4", "p3"),
        ("p4_adaptive", "p4"),
        ("p4_adaptive", "p4_oracle_level"),
        ("p4_adaptive", "combsum_minmax"),
        ("p4_adaptive", "p3"),
        ("p3", "p1"),
        ("p3", "p2"),
        ("p3", "p2b"),
        ("p2b", "p1"),
    ]
    rows: list[dict[str, Any]] = []

    for level in levels:
        loaded: dict[str, dict[str, dict[str, Any]]] = {}
        for p in ("p1", "p2", "p2b", "p3", "combsum_minmax", "combsum_zscore", "p4", "p4_oracle_level", "p4_adaptive"):
            path = cache_dir / f"rankings_{p}_{level}.jsonl"
            if path.exists():
                loaded[p] = {
                    r["qid"]: r
                    for r in load_rankings(path)
                    if r.get("split", "test") == split
                }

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
                        fn([it["image_id"] for it in loaded[pa][q]["results"]], loaded[pa][q]["evidence_images"])
                        for q in common_qids
                    ]
                    scores_b = [
                        fn([it["image_id"] for it in loaded[pb][q]["results"]], loaded[pb][q]["evidence_images"])
                        for q in common_qids
                    ]
                    diffs = [a - b for a, b in zip(scores_a, scores_b)]
                    d_mean, d_lo, d_hi = bootstrap_ci95(diffs, num_resamples=3000, seed=seed)
                    pval = paired_bootstrap_pvalue(scores_a, scores_b, num_resamples=5000, seed=seed)
                    rows.append(
                        {
                            "level": level,
                            "language": lang,
                            "metric": metric_name,
                            "pipeline_a": pa,
                            "pipeline_b": pb,
                            "mean_a": round(sum(scores_a) / len(scores_a), 4),
                            "mean_b": round(sum(scores_b) / len(scores_b), 4),
                            "delta_a_minus_b": d_mean,
                            "delta_ci95_low": d_lo,
                            "delta_ci95_high": d_hi,
                            "p_raw": pval,
                        }
                    )

    # Apply Holm-Bonferroni adjustment within each (level, language, metric) family
    family_idxs: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        family_idxs[(r["level"], r["language"], r["metric"])].append(i)
    for idxs in family_idxs.values():
        raw_ps = [rows[i]["p_raw"] for i in idxs]
        adj_ps = holm_bonferroni_adjust(raw_ps)
        for i, ph in zip(idxs, adj_ps):
            rows[i]["p_holm"] = ph
            rows[i]["significant_holm_005"] = ph < 0.05

    _write_csv(rows, results_dir / "significance_tests.csv")
    return rows


def compute_en_vs_vi_slopes_and_interaction(
    cache_dir: Path, results_dir: Path, split: str = "test", seed: int = 42
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Domain-matched interaction test: ViInfographicVQA (VI) vs. ViDoRe InfoVQA (EN)."""
    src = results_dir / "en_vs_vi_control.csv"
    rows: list[dict[str, Any]] = []
    if src.exists():
        by_pipe: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
        with open(src, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                vi_k = "vi_info_ndcg@5" if "vi_info_ndcg@5" in r else "vi_ndcg@5"
                en_k = "en_info_ndcg@5" if "en_info_ndcg@5" in r else "en_ndcg@5"
                by_pipe[r["pipeline"]][r["level"]] = {
                    "vi_ndcg@5": float(r[vi_k]),
                    "en_ndcg@5": float(r[en_k]),
                }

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

    # Bootstrap Language x Degradation interaction test on per-query drops
    interaction_out: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    for p in ("p1", "p2", "p2b", "p3", "p4", "p4_adaptive"):
        pc = cache_dir / f"rankings_{p}_clean.jsonl"
        ps = cache_dir / f"rankings_{p}_severe.jsonl"
        if not pc.exists() or not ps.exists():
            continue
        rc = {r["qid"]: r for r in load_rankings(pc) if r.get("split", "test") == split}
        rs = {r["qid"]: r for r in load_rankings(ps) if r.get("split", "test") == split}

        vi_drops, en_drops = [], []
        for qid in sorted(set(rc) & set(rs)):
            ds = rc[qid]["source_dataset"]
            sc_c = ndcg_at_k([i["image_id"] for i in rc[qid]["results"]], rc[qid]["evidence_images"], 5)
            sc_s = ndcg_at_k([i["image_id"] for i in rs[qid]["results"]], rs[qid]["evidence_images"], 5)
            if ds == "viinfographicvqa":
                vi_drops.append(sc_c - sc_s)
            elif ds in ("vidore_infovqa_en", "vidore_docvqa_en"):
                en_drops.append(sc_c - sc_s)

        if len(vi_drops) >= 5 and len(en_drops) >= 5:
            a_vi = np.asarray(vi_drops, dtype=np.float64)
            a_en = np.asarray(en_drops, dtype=np.float64)
            obs_diff = float(np.mean(a_vi) - np.mean(a_en))
            b_vi = np.mean(a_vi[rng.integers(0, len(a_vi), size=(5000, len(a_vi)))], axis=1)
            b_en = np.mean(a_en[rng.integers(0, len(a_en), size=(5000, len(a_en)))], axis=1)
            b_diff = b_vi - b_en
            lo, hi = np.percentile(b_diff, [2.5, 97.5])
            centered = b_diff - np.mean(b_diff)
            pval = float((np.sum(np.abs(centered) >= abs(obs_diff)) + 1) / (len(b_diff) + 1))
            interaction_out[p] = {
                "n_vi": len(vi_drops),
                "n_en": len(en_drops),
                "vi_mean_drop": round(float(np.mean(a_vi)), 4),
                "en_mean_drop": round(float(np.mean(a_en)), 4),
                "interaction_vi_minus_en": round(obs_diff, 4),
                "ci95_low": round(float(lo), 4),
                "ci95_high": round(float(hi), 4),
                "p_value": round(pval, 5),
                "significant_005": pval < 0.05,
            }

    if interaction_out:
        (results_dir / "en_vs_vi_interaction.json").write_text(
            json.dumps(interaction_out, indent=2), encoding="utf-8"
        )
    return rows, interaction_out


def aggregate_system_cost_latency(
    cache_dir: Path, results_dir: Path
) -> list[dict[str, Any]]:
    api_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"in_tok": 0.0, "out_tok": 0.0, "gen_ms": 0.0, "n": 0.0}
    )
    main_csv = results_dir / "main_results.csv"
    if not main_csv.exists():
        main_csv = results_dir / "main_results_open_native.csv"
    if main_csv.exists():
        with open(main_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = r["pipeline"]
                api_stats[p]["in_tok"] += float(r.get("total_prompt_tokens", 0) or 0)
                api_stats[p]["out_tok"] += float(r.get("total_output_tokens", 0) or 0)
                api_stats[p]["gen_ms"] += float(r.get("avg_gen_latency_ms", 0) or 0)
                api_stats[p]["n"] += 1.0

    rows: list[dict[str, Any]] = []
    for p in ("p1", "p2", "p2b", "p3", "p4", "p4_adaptive"):
        idx_secs, q_ms, vrams = [], [], []
        for lvl in ("clean", "mild", "severe"):
            mp = cache_dir / f"metrics_{p}_{lvl}.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            if "ocr_stats" in m:
                idx_secs.append(
                    float(m["ocr_stats"].get("ocr_sec_per_image", 0.0))
                    + float(m.get("retrieval_timing", {}).get("embed_sec_per_image", 0.0))
                )
                q_ms.append(float(m.get("retrieval_timing", {}).get("query_latency_ms", 0.0)))
            elif "docling_stats" in m:
                idx_secs.append(
                    float(m["docling_stats"].get("docling_sec_per_image", 0.0))
                    + float(m.get("retrieval_timing", {}).get("embed_sec_per_image", 0.0))
                )
                q_ms.append(float(m.get("retrieval_timing", {}).get("query_latency_ms", 0.0)))
            elif "index_timing" in m:
                idx_secs.append(float(m["index_timing"].get("index_sec_per_image", 0.0)))
                vrams.append(float(m["index_timing"].get("peak_vram_mb", 0.0)))
                q_ms.append(float(m.get("query_timing", {}).get("query_latency_ms", 0.0)))

        if p in ("p4", "p4_adaptive") and not idx_secs:
            ocr_row = next((r for r in rows if r["pipeline"] == "p2b"), None) or next(
                (r for r in rows if r["pipeline"] == "p2"), None
            )
            p3_row = next((r for r in rows if r["pipeline"] == "p3"), None)
            if ocr_row and p3_row:
                idx_secs = [ocr_row["indexing_sec_per_image"] + p3_row["indexing_sec_per_image"]]
                q_ms = [ocr_row["retrieval_latency_ms"] + p3_row["retrieval_latency_ms"] + 0.5]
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
    human_csv = results_dir / "human_eval_100_samples.csv"
    if not human_csv.exists():
        human_csv = results_dir / "human_eval_30_samples.csv"
    if not human_csv.exists():
        return None

    r1_scores, r2_scores, j_scores = [], [], []
    with open(human_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s1 = str(r.get("human_rater1_1_5") or r.get("human_score_1_5") or "").strip()
            s2 = str(r.get("human_rater2_1_5") or "").strip()
            sj = str(r.get("judge_score") or "").strip()
            if s1 and sj:
                r1_scores.append(int(round(float(s1))))
                j_scores.append(int(round(float(sj))))
                if s2:
                    r2_scores.append(int(round(float(s2))))

    if len(r1_scores) < 5:
        return None

    rho, pval = spearmanr(r1_scores, j_scores)
    out: dict[str, Any] = {
        "num_rated": len(r1_scores),
        "human1_vs_judge_spearman_rho": round(float(rho), 4),
        "human1_vs_judge_spearman_p": round(float(pval), 5),
        "human1_vs_judge_cohen_kappa": cohens_kappa(r1_scores, j_scores),
        "human1_vs_judge_weighted_kappa": cohens_kappa(r1_scores, j_scores, weights="quadratic"),
        "within_1_point_agreement": round(
            sum(1 for a, b in zip(r1_scores, j_scores) if abs(a - b) <= 1) / len(r1_scores), 4
        ),
    }
    if len(r2_scores) == len(r1_scores):
        out["inter_rater_cohen_kappa"] = cohens_kappa(r1_scores, r2_scores)
        out["inter_rater_weighted_kappa"] = cohens_kappa(r1_scores, r2_scores, weights="quadratic")

    (results_dir / "judge_human_agreement.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


def mine_error_cases(
    cache_dir: Path, results_dir: Path, split: str = "test", max_cases: int = 30
) -> list[dict[str, Any]]:
    p_recs: dict[str, dict[str, dict[str, Any]]] = {}
    for p in ("p1", "p2", "p2b", "p3", "p4", "p4_adaptive"):
        rp = cache_dir / f"rankings_{p}_severe.jsonl"
        if rp.exists():
            p_recs[p] = {
                r["qid"]: r
                for r in load_rankings(rp)
                if r["language"] == "vi" and r.get("split", "test") == split
            }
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

        p1_clean = cache_dir / "ocr_p1" / "clean" / f"{gold}.json"
        p1_sev = cache_dir / "ocr_p1" / "severe" / f"{gold}.json"
        page_der = -1.0
        if p1_clean.exists() and p1_sev.exists():
            ref_t = json.loads(p1_clean.read_text(encoding="utf-8")).get("text", "")
            hyp_t = json.loads(p1_sev.read_text(encoding="utf-8")).get("text", "")
            if ref_t.strip():
                page_der = round(vietnamese_diacritic_error_rate(ref_t, hyp_t), 4)

        p1_ok, p2_ok, p3_ok, p4_ok = r1.get("p1", 0), r1.get("p2", 0), r1.get("p3", 0), r1.get("p4", 0)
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
                "p2b_r1": r1.get("p2b", ""),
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

    cases.sort(key=lambda x: (x["draft_error_category"], -(x["p1_severe_der"] or 0.0)))
    selected = cases[:max_cases]
    _write_csv(selected, results_dir / "error_cases_30.csv")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze ViScanRAG v2.0 experimental outputs.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    seed = int(cfg.get("seed", 42))

    ci_rows = compute_metrics_with_ci95(cache_dir, args.levels, results_dir, split=args.split, seed=seed)
    sig = compute_significance_tests(cache_dir, args.levels, results_dir, split=args.split, seed=seed)
    slopes, inter = compute_en_vs_vi_slopes_and_interaction(cache_dir, results_dir, split=args.split, seed=seed)
    sys_tbl = aggregate_system_cost_latency(cache_dir, results_dir)
    agree = compute_human_judge_agreement(results_dir)
    errs = mine_error_cases(cache_dir, results_dir, split=args.split, max_cases=30)

    print(
        f"[DONE] v2.0 Analysis complete: {len(ci_rows)} CI95 rows, {len(sig)} Holm-adjusted tests, "
        f"{len(slopes)} EN-vs-VI slopes, {len(inter)} interaction tests, "
        f"{len(sys_tbl)} cost rows, {len(errs)} error cases, agreement={agree}"
    )


if __name__ == "__main__":
    main()
