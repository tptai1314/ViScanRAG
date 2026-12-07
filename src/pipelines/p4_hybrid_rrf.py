"""Pipeline P4: Weighted Reciprocal Rank Fusion (RRF) combining OCR + ColQwen2 rankings.

Supports:
  - Core `weighted_rrf_fuse` function (image_id str or tuple PageKey)
  - Full CLI ablation across weights w in {0.2, 0.3, 0.4, 0.5, 0.6, 0.7} for P2+P3 (and P1+P3)
  - Exports unified `rankings_p4_{level}.jsonl` plus CSV summary tables:
      * results/retrieval_summary.csv
      * results/rrf_ablation.csv
      * results/ablation_by_domain.csv
      * results/en_vs_vi_control.csv

Usage:
    python -m src.pipelines.p4_hybrid_rrf --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Hashable, Sequence

from src.pipelines.common import (
    evaluate_ranking_records,
    load_config,
    load_rankings,
    save_rankings,
)

PageKey = Hashable


def weighted_rrf_fuse(
    ranked_ocr: Sequence[PageKey],
    ranked_visual: Sequence[PageKey],
    weight_ocr: float = 0.4,
    k: int = 60,
    top_k: int = 20,
) -> list[tuple[PageKey, float]]:
    """Fuse two page-level ranked lists via weighted Reciprocal Rank Fusion.

    Score(p) = weight_ocr / (k + rank_ocr(p)) + (1 - weight_ocr) / (k + rank_visual(p))
    """
    weight_visual = 1.0 - weight_ocr
    scores: dict[PageKey, float] = defaultdict(float)

    for rank, page in enumerate(ranked_ocr, start=1):
        scores[page] += weight_ocr / float(k + rank)

    for rank, page in enumerate(ranked_visual, start=1):
        scores[page] += weight_visual / float(k + rank)

    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return fused[:top_k]


def fuse_ranking_files(
    ocr_records: Sequence[dict[str, Any]],
    vis_records: Sequence[dict[str, Any]],
    weight_ocr: float = 0.4,
    k: int = 60,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    ocr_by_qid = {r["qid"]: r for r in ocr_records}
    vis_by_qid = {r["qid"]: r for r in vis_records}

    fused_records: list[dict[str, Any]] = []
    for qid, rec_o in ocr_by_qid.items():
        if qid not in vis_by_qid:
            continue
        rec_v = vis_by_qid[qid]
        ranked_o = [it["image_id"] for it in rec_o["results"]]
        ranked_v = [it["image_id"] for it in rec_v["results"]]
        fused = weighted_rrf_fuse(
            ranked_o, ranked_v, weight_ocr=weight_ocr, k=k, top_k=top_k
        )
        fused_records.append(
            {
                "qid": qid,
                "source_dataset": rec_o["source_dataset"],
                "language": rec_o["language"],
                "evidence_images": rec_o["evidence_images"],
                "results": [
                    {"image_id": iid, "score": round(float(sc), 6), "rank": rank}
                    for rank, (iid, sc) in enumerate(fused, start=1)
                ],
            }
        )
    return fused_records


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pipeline P4 (Weighted Hybrid RRF).")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    rrf_cfg = cfg["retrieval"]["rrf"]
    k = int(rrf_cfg.get("k", 60))
    default_w = float(rrf_cfg.get("default_weight_p2", 0.4))
    ablation_ws = [float(w) for w in rrf_cfg.get("ablation_weights_p2", [0.2, 0.3, 0.4, 0.5, 0.6, 0.7])]

    retrieval_summary_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []
    en_vi_rows: list[dict[str, Any]] = []

    for level in args.levels:
        loaded: dict[str, list[dict[str, Any]]] = {}
        for pname in ("p1", "p2", "p3"):
            p = cache_dir / f"rankings_{pname}_{level}.jsonl"
            if p.exists():
                loaded[pname] = load_rankings(p)

        # Fuse P2 + P3 (primary P4) and P1 + P3 (comparison)
        if "p2" in loaded and "p3" in loaded:
            for w in ablation_ws:
                fused = fuse_ranking_files(loaded["p2"], loaded["p3"], weight_ocr=w, k=k)
                ev = evaluate_ranking_records(fused)
                vi_m = ev.get("lang:vi", {})
                en_m = ev.get("lang:en", {})
                ablation_rows.append(
                    {
                        "pair": "p2+p3",
                        "level": level,
                        "weight_ocr": w,
                        "vi_recall@1": vi_m.get("recall@1", 0.0),
                        "vi_recall@5": vi_m.get("recall@5", 0.0),
                        "vi_ndcg@5": vi_m.get("ndcg@5", 0.0),
                        "en_recall@1": en_m.get("recall@1", 0.0),
                        "en_ndcg@5": en_m.get("ndcg@5", 0.0),
                    }
                )
                if abs(w - default_w) < 1e-6:
                    loaded["p4"] = fused
                    save_rankings(fused, cache_dir / f"rankings_p4_{level}.jsonl")
                    (cache_dir / f"metrics_p4_{level}.json").write_text(
                        json.dumps(
                            {
                                "pipeline": "p4_hybrid_rrf",
                                "level": level,
                                "weight_p2": default_w,
                                "k": k,
                                "metrics": ev,
                            },
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )

        if "p1" in loaded and "p3" in loaded:
            for w in ablation_ws:
                fused_13 = fuse_ranking_files(loaded["p1"], loaded["p3"], weight_ocr=w, k=k)
                ev = evaluate_ranking_records(fused_13)
                vi_m = ev.get("lang:vi", {})
                en_m = ev.get("lang:en", {})
                ablation_rows.append(
                    {
                        "pair": "p1+p3",
                        "level": level,
                        "weight_ocr": w,
                        "vi_recall@1": vi_m.get("recall@1", 0.0),
                        "vi_recall@5": vi_m.get("recall@5", 0.0),
                        "vi_ndcg@5": vi_m.get("ndcg@5", 0.0),
                        "en_recall@1": en_m.get("recall@1", 0.0),
                        "en_ndcg@5": en_m.get("ndcg@5", 0.0),
                    }
                )

        # Collect summary tables across all available pipelines P1-P4
        for pname, recs in loaded.items():
            ev = evaluate_ranking_records(recs)
            vi_m = ev.get("lang:vi", {})
            en_m = ev.get("lang:en", {})
            all_m = ev.get("all", {})
            retrieval_summary_rows.append(
                {
                    "pipeline": pname,
                    "level": level,
                    "vi_recall@1": vi_m.get("recall@1", 0.0),
                    "vi_recall@5": vi_m.get("recall@5", 0.0),
                    "vi_ndcg@5": vi_m.get("ndcg@5", 0.0),
                    "en_recall@1": en_m.get("recall@1", 0.0),
                    "en_recall@5": en_m.get("recall@5", 0.0),
                    "en_ndcg@5": en_m.get("ndcg@5", 0.0),
                    "all_ndcg@5": all_m.get("ndcg@5", 0.0),
                }
            )
            for ds in ("viocrvqa", "viinfographicvqa", "vitextvqa", "vidore_docvqa_en"):
                dm = ev.get(f"dataset:{ds}")
                if dm:
                    domain_rows.append(
                        {
                            "pipeline": pname,
                            "level": level,
                            "dataset": ds,
                            "num_queries": dm["num_queries"],
                            "recall@1": dm["recall@1"],
                            "recall@5": dm["recall@5"],
                            "ndcg@5": dm["ndcg@5"],
                        }
                    )
            if level in ("clean", "severe"):
                en_vi_rows.append(
                    {
                        "pipeline": pname,
                        "level": level,
                        "vi_ndcg@5": vi_m.get("ndcg@5", 0.0),
                        "vi_recall@1": vi_m.get("recall@1", 0.0),
                        "en_ndcg@5": en_m.get("ndcg@5", 0.0),
                        "en_recall@1": en_m.get("recall@1", 0.0),
                    }
                )

    _write_csv(retrieval_summary_rows, results_dir / "retrieval_summary.csv")
    _write_csv(ablation_rows, results_dir / "rrf_ablation.csv")
    _write_csv(domain_rows, results_dir / "ablation_by_domain.csv")
    _write_csv(en_vi_rows, results_dir / "en_vs_vi_control.csv")
    print(f"[DONE] Saved P4 rankings & summary CSVs under {results_dir}")


if __name__ == "__main__":
    main()
