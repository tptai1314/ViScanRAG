"""End-to-end mock integration test verifying P4 RRF, analyze_results, and plot_paper_figures.

Runs entirely inside a temporary directory so zero mock data ever touches the workspace `results/`.
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from src.eval.analyze_results import (
    aggregate_system_cost_latency,
    compute_en_vs_vi_slopes,
    compute_human_judge_agreement,
    compute_significance_tests,
    mine_error_cases,
)
from src.eval.export_latex_tables import (
    export_domain_table,
    export_en_vs_vi_table,
    export_main_table,
    export_system_table,
)
from src.eval.plot_paper_figures import (
    plot_fig2_degradation,
    plot_fig3_domain_and_ablation,
    plot_fig4_der_and_tradeoff,
)
from src.pipelines.common import evaluate_ranking_records, save_rankings
from src.pipelines.p4_hybrid_rrf import fuse_ranking_files, quality_aware_rrf_fuse


def _make_mock_rankings(
    hit_rate_vi: float, hit_rate_en: float
) -> list[dict]:
    records = []
    domains = ["viocrvqa", "viinfographicvqa", "vitextvqa"]
    for i in range(30):
        ds = domains[i % 3]
        gold = f"{ds}_{i}"
        hit = (i / 30.0) < hit_rate_vi
        ranked = [gold, f"{ds}_x", f"{ds}_y"] if hit else [f"{ds}_x", gold, f"{ds}_y"]
        records.append(
            {
                "qid": f"{ds}_q{i}",
                "source_dataset": ds,
                "language": "vi",
                "evidence_images": [gold],
                "results": [
                    {"image_id": iid, "score": 1.0 - 0.1 * r, "rank": r}
                    for r, iid in enumerate(ranked, start=1)
                ],
            }
        )
    for i in range(20):
        gold = f"vidore_{i}"
        hit = (i / 20.0) < hit_rate_en
        ranked = [gold, "vidore_x", "vidore_y"] if hit else ["vidore_x", gold, "vidore_y"]
        records.append(
            {
                "qid": f"en_q{i}",
                "source_dataset": "vidore_docvqa_en",
                "language": "en",
                "evidence_images": [gold],
                "results": [
                    {"image_id": iid, "score": 1.0 - 0.1 * r, "rank": r}
                    for r, iid in enumerate(ranked, start=1)
                ],
            }
        )
    return records


def run_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cache_dir = root / "cache"
        res_dir = root / "results"
        fig_dir = res_dir / "figures"
        cache_dir.mkdir(parents=True)
        res_dir.mkdir(parents=True)

        rates = {
            "clean": {"p1": (0.75, 0.85), "p2": (0.80, 0.88), "p3": (0.82, 0.90)},
            "mild": {"p1": (0.60, 0.78), "p2": (0.68, 0.82), "p3": (0.78, 0.86)},
            "severe": {"p1": (0.35, 0.60), "p2": (0.45, 0.68), "p3": (0.70, 0.80)},
        }

        ret_rows, dom_rows, abl_rows, en_vi_rows = [], [], [], []
        for lvl, cfg_lvl in rates.items():
            loaded = {}
            for p, (r_vi, r_en) in cfg_lvl.items():
                recs = _make_mock_rankings(r_vi, r_en)
                save_rankings(recs, cache_dir / f"rankings_{p}_{lvl}.jsonl")
                loaded[p] = recs
                meta = (
                    {"ocr_stats": {"ocr_sec_per_image": 0.4}, "retrieval_timing": {"embed_sec_per_image": 0.05, "query_latency_ms": 12.0}}
                    if p == "p1"
                    else {"docling_stats": {"docling_sec_per_image": 1.1}, "retrieval_timing": {"embed_sec_per_image": 0.05, "query_latency_ms": 13.0}}
                    if p == "p2"
                    else {"index_timing": {"index_sec_per_image": 0.8, "peak_vram_mb": 7200.0}, "query_timing": {"query_latency_ms": 48.0}}
                )
                (cache_dir / f"metrics_{p}_{lvl}.json").write_text(json.dumps(meta), encoding="utf-8")

            for w in (0.2, 0.4, 0.6):
                fused = fuse_ranking_files(loaded["p2"], loaded["p3"], weight_ocr=w, k=60)
                ev = evaluate_ranking_records(fused)
                abl_rows.append(
                    {
                        "pair": "p2+p3",
                        "level": lvl,
                        "weight_ocr": w,
                        "vi_recall@1": ev["lang:vi"]["recall@1"],
                        "vi_recall@5": ev["lang:vi"]["recall@5"],
                        "vi_ndcg@5": ev["lang:vi"]["ndcg@5"],
                        "en_recall@1": ev["lang:en"]["recall@1"],
                        "en_ndcg@5": ev["lang:en"]["ndcg@5"],
                    }
                )
                if abs(w - 0.4) < 1e-6:
                    loaded["p4"] = fused
                    save_rankings(fused, cache_dir / f"rankings_p4_{lvl}.jsonl")

            for p, recs in loaded.items():
                ev = evaluate_ranking_records(recs)
                ret_rows.append(
                    {
                        "pipeline": p,
                        "level": lvl,
                        "vi_recall@1": ev["lang:vi"]["recall@1"],
                        "vi_recall@5": ev["lang:vi"]["recall@5"],
                        "vi_ndcg@5": ev["lang:vi"]["ndcg@5"],
                        "en_recall@1": ev["lang:en"]["recall@1"],
                        "en_recall@5": ev["lang:en"]["recall@5"],
                        "en_ndcg@5": ev["lang:en"]["ndcg@5"],
                        "all_ndcg@5": ev["all"]["ndcg@5"],
                    }
                )
                for ds in ("viocrvqa", "viinfographicvqa", "vitextvqa"):
                    dom_rows.append(
                        {
                            "pipeline": p,
                            "level": lvl,
                            "dataset": ds,
                            "num_queries": ev[f"dataset:{ds}"]["num_queries"],
                            "recall@1": ev[f"dataset:{ds}"]["recall@1"],
                            "recall@5": ev[f"dataset:{ds}"]["recall@5"],
                            "ndcg@5": ev[f"dataset:{ds}"]["ndcg@5"],
                        }
                    )
                if lvl in ("clean", "severe"):
                    en_vi_rows.append(
                        {
                            "pipeline": p,
                            "level": lvl,
                            "vi_ndcg@5": ev["lang:vi"]["ndcg@5"],
                            "vi_recall@1": ev["lang:vi"]["recall@1"],
                            "en_ndcg@5": ev["lang:en"]["ndcg@5"],
                            "en_recall@1": ev["lang:en"]["recall@1"],
                        }
                    )

        for name, rows in (
            ("retrieval_summary.csv", ret_rows),
            ("ablation_by_domain.csv", dom_rows),
            ("rrf_ablation.csv", abl_rows),
            ("en_vs_vi_control.csv", en_vi_rows),
        ):
            with open(res_dir / name, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        # Mock DER & human eval CSVs
        with open(res_dir / "der_p1_summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["pipeline", "level", "scope", "num_images", "mean_der"])
            w.writeheader()
            for lvl, val in (("mild", 0.14), ("severe", 0.36)):
                for sc in ("viocrvqa", "viinfographicvqa", "vitextvqa", "all_vi"):
                    w.writerow({"pipeline": "p1_paddleocr", "level": lvl, "scope": sc, "num_images": 150, "mean_der": val})

        with open(res_dir / "human_eval_30_samples.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["qid", "judge_score", "human_score_1_5"])
            w.writeheader()
            for i in range(10):
                sc = (i % 5) + 1
                w.writerow({"qid": f"q{i}", "judge_score": sc, "human_score_1_5": sc})

        # Run full analysis + figure plotting
        sig = compute_significance_tests(cache_dir, ["clean", "mild", "severe"], res_dir)
        slopes = compute_en_vs_vi_slopes(res_dir)
        sys_tbl = aggregate_system_cost_latency(cache_dir, res_dir)
        agree = compute_human_judge_agreement(res_dir)
        errs = mine_error_cases(cache_dir, res_dir)

        assert len(sig) > 0 and len(slopes) == 4 and len(sys_tbl) == 4
        assert agree is not None and agree["spearman_rho"] == 1.0
        assert len(errs) > 0

        plot_fig2_degradation(res_dir, fig_dir)
        plot_fig3_domain_and_ablation(res_dir, fig_dir)
        plot_fig4_der_and_tradeoff(res_dir, fig_dir)

        for stem in ("fig2_degradation_curves", "fig3_domain_and_ablation", "fig4_der_and_tradeoff"):
            assert (fig_dir / f"{stem}.png").exists()
            assert (fig_dir / f"{stem}.pdf").exists()

        # Verify Quality-Aware Adaptive RRF & LaTeX table exporter
        q_fused = quality_aware_rrf_fuse(
            ["doc_ocr", "doc_vis"],
            ["doc_vis", "doc_ocr"],
            quality_by_page={"doc_ocr": 0.1, "doc_vis": 0.1},
            w_min=0.15,
            w_max=0.55,
            k=60,
        )
        assert q_fused[0][0] == "doc_vis"

        tex_dir = root / "tables"
        t_main = export_main_table(res_dir, tex_dir)
        t_dom = export_domain_table(res_dir, tex_dir)
        t_envi = export_en_vs_vi_table(res_dir, tex_dir)
        t_sys = export_system_table(res_dir, tex_dir)
        assert all(p is not None and p.exists() for p in (t_main, t_dom, t_envi, t_sys))

    print("[PASS] End-to-end mock integration test passed 100%!")


if __name__ == "__main__":
    run_test()
