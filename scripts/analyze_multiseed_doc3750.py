"""Compute 3-seed (42, 102, 202) Mean +/- Std and paired bootstrap p-values for doc3750_e1."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

from src.eval.retrieval_metrics import ndcg_at_k, paired_bootstrap_pvalue, recall_at_k
from src.pipelines.common import evaluate_ranking_records, load_rankings


def main() -> None:
    tags = [
        ("s42", "p3_cons_only_doc3750_e1"),
        ("s102", "p3_cons_only_doc3750_e1_s102"),
        ("s202", "p3_cons_only_doc3750_e1_s202"),
    ]
    for sd, tg in tags:
        print(f"=== {sd} ({tg}) ===")
        print(Path(f"results/semi_supervised_eval_{tg}.csv").read_text(encoding="utf-8").strip())

    summary_rows: list[dict[str, object]] = []
    per_seed_rows: list[dict[str, object]] = []

    print("\n=== 3-SEED MEAN +/- STD + PAIRED BOOTSTRAP TESTS ===")
    for lvl in ("clean", "mild", "severe"):
        r1s: list[float] = []
        n5s: list[float] = []
        ens: list[float] = []
        ds_keys = (
            "dataset:viocrvqa",
            "dataset:viinfographicvqa",
            "dataset:vitextvqa",
            "dataset:vidore_infovqa_en",
        )
        ds_n5: dict[str, list[float]] = {d: [] for d in ds_keys}
        ds_r1: dict[str, list[float]] = {d: [] for d in ds_keys}
        per_q_n5: dict[str, list[float]] = {}
        per_q_r1: dict[str, list[float]] = {}

        for sd, tg in tags:
            recs = load_rankings(Path(f"artifacts_cache/rankings_{tg}_{lvl}.jsonl"))
            ev = evaluate_ranking_records(recs, split="test")
            r1s.append(ev["lang:vi"]["recall@1"])
            n5s.append(ev["lang:vi"]["ndcg@5"])
            ens.append(ev["lang:en"]["ndcg@5"])
            for d in ds_keys:
                ds_n5[d].append(ev[d]["ndcg@5"])
                ds_r1[d].append(ev[d]["recall@1"])
            per_seed_rows.append(
                {
                    "seed": sd,
                    "level": lvl,
                    "vi_r1": round(ev["lang:vi"]["recall@1"], 4),
                    "vi_ndcg5": round(ev["lang:vi"]["ndcg@5"], 4),
                    "en_ndcg5": round(ev["lang:en"]["ndcg@5"], 4),
                    "viocr_ndcg5": round(ev["dataset:viocrvqa"]["ndcg@5"], 4),
                    "viinfo_ndcg5": round(ev["dataset:viinfographicvqa"]["ndcg@5"], 4),
                    "vitext_ndcg5": round(ev["dataset:vitextvqa"]["ndcg@5"], 4),
                }
            )
            for r in recs:
                if r.get("split", "test") == "test" and r["language"] == "vi":
                    ids = [x["image_id"] for x in r["results"]]
                    per_q_n5.setdefault(r["qid"], []).append(ndcg_at_k(ids, r["evidence_images"], 5))
                    per_q_r1.setdefault(r["qid"], []).append(recall_at_k(ids, r["evidence_images"], 1))

        avg_by_q = {q: sum(v) / len(v) for q, v in per_q_n5.items()}
        p_vs: dict[str, tuple[float, float]] = {}
        for base in ("p3", "p3_sup_only_u0", "p3_cons_only_u1000"):
            bp = Path(f"artifacts_cache/rankings_{base}_{lvl}.jsonl")
            if not bp.exists():
                continue
            brecs = load_rankings(bp)
            b_by_q = {
                r["qid"]: ndcg_at_k([x["image_id"] for x in r["results"]], r["evidence_images"], 5)
                for r in brecs
                if r.get("split", "test") == "test" and r["language"] == "vi"
            }
            common = sorted(q for q in avg_by_q if q in b_by_q)
            sa = [avg_by_q[q] for q in common]
            sb = [b_by_q[q] for q in common]
            d_m = sum(a - b for a, b in zip(sa, sb)) / len(common)
            pv = paired_bootstrap_pvalue(sa, sb, num_resamples=5000, seed=42)
            p_vs[base] = (d_m, pv)

        r1_m, r1_sd = statistics.mean(r1s), statistics.stdev(r1s)
        n5_m, n5_sd = statistics.mean(n5s), statistics.stdev(n5s)
        en_m, en_sd = statistics.mean(ens), statistics.stdev(ens)
        print(
            f"{lvl.upper():6s}: VI R@1={r1_m:.4f}+/-{r1_sd:.4f} {[round(x,4) for x in r1s]} | "
            f"VI NDCG@5={n5_m:.4f}+/-{n5_sd:.4f} {[round(x,4) for x in n5s]} | "
            f"EN NDCG@5={en_m:.4f}+/-{en_sd:.4f}"
        )
        for bk, (dm, pv) in p_vs.items():
            print(f"        vs {bk:18s}: delta_NDCG@5={dm:+.4f} (p={pv:.4f})")
        for d in ds_keys:
            print(
                f"        {d:26s}: NDCG@5={statistics.mean(ds_n5[d]):.4f}+/-{statistics.stdev(ds_n5[d]):.4f} "
                f"{[round(x,4) for x in ds_n5[d]]}"
            )

        summary_rows.append(
            {
                "level": lvl,
                "vi_r1_mean": round(r1_m, 4),
                "vi_r1_std": round(r1_sd, 4),
                "vi_ndcg5_mean": round(n5_m, 4),
                "vi_ndcg5_std": round(n5_sd, 4),
                "en_ndcg5_mean": round(en_m, 4),
                "en_ndcg5_std": round(en_sd, 4),
                "delta_vs_p3": round(p_vs["p3"][0], 4),
                "p_vs_p3": round(p_vs["p3"][1], 4),
                "delta_vs_sup": round(p_vs["p3_sup_only_u0"][0], 4),
                "p_vs_sup": round(p_vs["p3_sup_only_u0"][1], 4),
                "viocr_ndcg5_mean": round(statistics.mean(ds_n5["dataset:viocrvqa"]), 4),
                "viocr_ndcg5_std": round(statistics.stdev(ds_n5["dataset:viocrvqa"]), 4),
                "viinfo_ndcg5_mean": round(statistics.mean(ds_n5["dataset:viinfographicvqa"]), 4),
                "viinfo_ndcg5_std": round(statistics.stdev(ds_n5["dataset:viinfographicvqa"]), 4),
                "vitext_ndcg5_mean": round(statistics.mean(ds_n5["dataset:vitextvqa"]), 4),
                "vitext_ndcg5_std": round(statistics.stdev(ds_n5["dataset:vitextvqa"]), 4),
            }
        )

    out_summary = Path("results/semi_supervised_multiseed_doc3750.csv")
    with open(out_summary, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    out_seeds = Path("results/semi_supervised_multiseed_doc3750_per_seed.csv")
    with open(out_seeds, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    print(f"\nSaved -> {out_summary} & {out_seeds}")


if __name__ == "__main__":
    main()
