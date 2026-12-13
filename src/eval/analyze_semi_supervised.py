"""Analyze saved Semi-Supervised QLoRA rankings by domain, paired bootstrap, and qualitative wins."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.eval.analyze_results import bootstrap_ci95
from src.eval.retrieval_metrics import ndcg_at_k, paired_bootstrap_pvalue, recall_at_k
from src.pipelines.common import load_qa, load_rankings

TAGS = [
    "p3",
    "p3_sup_only_u0",
    "p3_cons_only_u1000",
    "p3_pseudo_only_u1000",
    "p3_full_u250",
    "p3_full_u500",
    "p3_full_u1000",
]
LEVELS = ["clean", "mild", "severe"]
DOMAINS = ["viocrvqa", "viinfographicvqa", "vitextvqa", "orig_vi", "vi_all", "vidore_infovqa_en"]


def _load_test_records(path: Path) -> dict[str, dict[str, Any]]:
    recs = load_rankings(path)
    return {r["qid"]: r for r in recs if r.get("split") == "test"}


def _per_query_metrics(recs: dict[str, dict[str, Any]], qids: list[str]) -> tuple[list[float], list[float], list[float]]:
    r1s, r5s, n5s = [], [], []
    for q in qids:
        rec = recs[q]
        ranked = [x["image_id"] for x in rec["results"]]
        gold = rec["evidence_images"]
        r1s.append(recall_at_k(ranked, gold, 1))
        r5s.append(recall_at_k(ranked, gold, 5))
        n5s.append(ndcg_at_k(ranked, gold, 5))
    return r1s, r5s, n5s


def main() -> None:
    cache_dir = Path("artifacts_cache")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    qa_by_qid = {r["qid"]: r for r in load_qa("data/annotations/benchmark_qa.jsonl")}

    per_domain_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    all_recs: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for tag in TAGS:
        for lvl in LEVELS:
            p = cache_dir / f"rankings_{tag}_{lvl}.jsonl"
            if p.exists():
                all_recs[(tag, lvl)] = _load_test_records(p)

    # 1. Per-domain breakdown
    for tag in TAGS:
        for lvl in LEVELS:
            recs = all_recs.get((tag, lvl), {})
            if not recs:
                continue
            for dom in DOMAINS:
                if dom == "vi_all":
                    qids = [q for q, r in recs.items() if r.get("language") == "vi"]
                elif dom == "orig_vi":
                    qids = [
                        q for q, r in recs.items()
                        if r.get("language") == "vi" and r.get("source_dataset") in ("viinfographicvqa", "vitextvqa")
                    ]
                else:
                    qids = [q for q, r in recs.items() if r.get("source_dataset") == dom]
                if not qids:
                    continue
                r1s, r5s, n5s = _per_query_metrics(recs, qids)
                m_n5, lo, hi = bootstrap_ci95(n5s, num_resamples=3000, seed=42)
                per_domain_rows.append(
                    {
                        "tag": tag,
                        "level": lvl,
                        "domain": dom,
                        "n": len(qids),
                        "recall@1": round(sum(r1s) / len(r1s), 4),
                        "recall@5": round(sum(r5s) / len(r5s), 4),
                        "ndcg@5": round(m_n5, 4),
                        "ndcg5_ci95": f"[{lo:.4f}, {hi:.4f}]",
                    }
                )

    out_dom = results_dir / "semi_supervised_per_domain.csv"
    with open(out_dom, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_domain_rows[0].keys()))
        w.writeheader()
        w.writerows(per_domain_rows)
    print(f"[DONE] Saved {len(per_domain_rows)} rows -> {out_dom}")

    # 2. Key paired bootstrap comparisons (VI Test n=315)
    pairs = [
        ("p3_cons_only_u1000", "p3"),
        ("p3_cons_only_u1000", "p3_sup_only_u0"),
        ("p3_cons_only_u1000", "p3_pseudo_only_u1000"),
        ("p3_cons_only_u1000", "p3_full_u1000"),
        ("p3_pseudo_only_u1000", "p3_sup_only_u0"),
        ("p3_full_u250", "p3_sup_only_u0"),
        ("p3_sup_only_u0", "p3"),
        ("p3_full_u1000", "p3"),
    ]
    for a, b in pairs:
        for lvl in LEVELS:
            ra = all_recs.get((a, lvl), {})
            rb = all_recs.get((b, lvl), {})
            qids = sorted(q for q in ra if q in rb and ra[q].get("language") == "vi")
            if not qids:
                continue
            r1a, _, n5a = _per_query_metrics(ra, qids)
            r1b, _, n5b = _per_query_metrics(rb, qids)
            delta_n5 = (sum(n5a) - sum(n5b)) / len(qids)
            delta_r1 = (sum(r1a) - sum(r1b)) / len(qids)
            p_n5 = paired_bootstrap_pvalue(n5a, n5b, num_resamples=5000, seed=42)
            p_r1 = paired_bootstrap_pvalue(r1a, r1b, num_resamples=5000, seed=42)
            paired_rows.append(
                {
                    "system_a": a,
                    "system_b": b,
                    "level": lvl,
                    "n": len(qids),
                    "delta_ndcg5": round(delta_n5, 4),
                    "p_ndcg5": round(p_n5, 4),
                    "delta_r1": round(delta_r1, 4),
                    "p_r1": round(p_r1, 4),
                }
            )

    out_pair = results_dir / "semi_supervised_paired_tests.csv"
    with open(out_pair, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)
    print(f"[DONE] Saved {len(paired_rows)} paired tests -> {out_pair}")

    # 3. Qualitative recovery cases on Severe where p3 missed Top-5/Top-1 but cons_only got Rank 1
    ra_sev = all_recs.get(("p3_cons_only_u1000", "severe"), {})
    rb_sev = all_recs.get(("p3", "severe"), {})
    rsup_sev = all_recs.get(("p3_sup_only_u0", "severe"), {})
    wins = []
    for qid, rec_c in ra_sev.items():
        if rec_c.get("language") != "vi" or qid not in rb_sev:
            continue
        gold = set(rec_c["evidence_images"])
        rank_c = next((x["rank"] for x in rec_c["results"] if x["image_id"] in gold), 99)
        rank_p3 = next((x["rank"] for x in rb_sev[qid]["results"] if x["image_id"] in gold), 99)
        rank_sup = next((x["rank"] for x in rsup_sev[qid]["results"] if x["image_id"] in gold), 99) if qid in rsup_sev else 99
        if rank_c == 1 and rank_p3 > 5:
            qinfo = qa_by_qid.get(qid, {})
            wins.append(
                {
                    "qid": qid,
                    "dataset": rec_c.get("source_dataset"),
                    "gold_id": rec_c["evidence_images"][0],
                    "question": qinfo.get("question", ""),
                    "answers": qinfo.get("answers", []),
                    "p3_rank": rank_p3,
                    "sup_rank": rank_sup,
                    "cons_rank": rank_c,
                    "p3_top1": rb_sev[qid]["results"][0]["image_id"],
                }
            )
    wins.sort(key=lambda x: (-x["p3_rank"], -x["sup_rank"]))
    out_wins = results_dir / "semi_supervised_qualitative_wins.json"
    out_wins.write_text(json.dumps(wins[:20], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Found {len(wins)} severe Top-1 recoveries (p3 rank > 5 -> cons rank 1); saved top 20 -> {out_wins}")


if __name__ == "__main__":
    main()
