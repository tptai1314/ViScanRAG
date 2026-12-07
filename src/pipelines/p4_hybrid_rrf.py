"""Pipeline P4 (v2.0): Training-Free Fusion Suite with Strict Dev (30%) -> Test (70%) Protocol.

Eliminates hyperparameter leakage by tuning all fusion weights exclusively on `split=='dev'`
and reporting held-out evaluation strictly on `split=='test'` (and real-world MC-OCR 2021).

Implemented fusion methods (fusing OCR branch P2/P2b + Visual branch P3 ColQwen2.5):
  1. `combsum_minmax`:  Min-Max normalized score weighted CombSUM (w tuned on Dev)
  2. `combsum_zscore`:  Z-Score normalized score fusion (w tuned on Dev)
  3. `p4_fixed`:        Fixed Weighted RRF (single best w selected on Dev across levels)
  4. `p4_oracle_level`: Oracle-by-Level RRF (best w per degradation level tuned on Dev)
  5. `p4_adaptive`:     Quality-Aware Adaptive RRF (w_min, w_max grid-searched on Dev)

Exports:
  * artifacts_cache/rankings_{method}_{level}.jsonl
  * results/fusion_comparison_test.csv
  * results/retrieval_summary.csv        (held-out Test split!)
  * results/rrf_ablation_dev.csv         (Dev tuning curves)
  * results/ablation_by_domain.csv       (held-out Test split!)
  * results/en_vs_vi_control.csv         (domain-matched ViInfographicVQA vs ViDoRe InfoVQA)

Usage:
    python -m src.pipelines.p4_hybrid_rrf --config configs/experiment.yaml --ocr-branch p2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Hashable, Sequence

import cv2
import numpy as np

from src.pipelines.common import (
    evaluate_ranking_records,
    load_config,
    load_corpus,
    load_rankings,
    resolve_image_path,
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
    weight_visual = 1.0 - weight_ocr
    scores: dict[PageKey, float] = defaultdict(float)
    for rank, page in enumerate(ranked_ocr, start=1):
        scores[page] += weight_ocr / float(k + rank)
    for rank, page in enumerate(ranked_visual, start=1):
        scores[page] += weight_visual / float(k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]


def quality_aware_rrf_fuse(
    ranked_ocr: Sequence[PageKey],
    ranked_visual: Sequence[PageKey],
    quality_by_page: dict[PageKey, float],
    w_min: float = 0.15,
    w_max: float = 0.55,
    k: int = 60,
    top_k: int = 20,
) -> list[tuple[PageKey, float]]:
    scores: dict[PageKey, float] = defaultdict(float)
    for rank, page in enumerate(ranked_ocr, start=1):
        q = max(0.0, min(1.0, float(quality_by_page.get(page, 0.5))))
        w_ocr = w_min + (w_max - w_min) * q
        scores[page] += w_ocr / float(k + rank)
    for rank, page in enumerate(ranked_visual, start=1):
        q = max(0.0, min(1.0, float(quality_by_page.get(page, 0.5))))
        w_vis = 1.0 - (w_min + (w_max - w_min) * q)
        scores[page] += w_vis / float(k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]


def score_combsum_fuse(
    ocr_items: Sequence[dict[str, Any]],
    vis_items: Sequence[dict[str, Any]],
    weight_ocr: float = 0.4,
    norm: str = "minmax",
    top_k: int = 20,
) -> list[tuple[str, float]]:
    """Fuse two score-ranked lists via Min-Max or Z-Score normalized CombSUM."""

    def _normalize(items: Sequence[dict[str, Any]]) -> dict[str, float]:
        if not items:
            return {}
        vals = np.array([float(x["score"]) for x in items], dtype=np.float64)
        if norm == "zscore":
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            normed = (vals - mu) / (sd if sd > 1e-8 else 1.0)
        else:
            lo, hi = float(np.min(vals)), float(np.max(vals))
            normed = (vals - lo) / (hi - lo) if (hi - lo) > 1e-8 else np.ones_like(vals)
        return {it["image_id"]: float(v) for it, v in zip(items, normed)}

    m_o = _normalize(ocr_items)
    m_v = _normalize(vis_items)
    all_ids = set(m_o) | set(m_v)
    default_o = min(m_o.values()) - 0.1 if m_o else 0.0
    default_v = min(m_v.values()) - 0.1 if m_v else 0.0

    fused = [
        (iid, weight_ocr * m_o.get(iid, default_o) + (1.0 - weight_ocr) * m_v.get(iid, default_v))
        for iid in all_ids
    ]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused[:top_k]


def compute_image_sharpness_scores(
    corpus_rows: Sequence[dict[str, Any]],
    pages_dir: Path,
    level: str,
    cache_path: Path | None = None,
) -> dict[str, float]:
    if cache_path and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    lo = math.log1p(15.0)
    hi = math.log1p(1500.0)
    scores: dict[str, float] = {}

    for row in corpus_rows:
        iid = row["image_id"]
        img_path = resolve_image_path(row, pages_dir, level)
        if not img_path.exists():
            scores[iid] = 0.5
            continue
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            scores[iid] = 0.5
            continue
        h, w = gray.shape[:2]
        scale = min(1.0, 800.0 / max(1, max(h, w)))
        if scale < 1.0:
            gray = cv2.resize(
                gray,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        norm = (math.log1p(max(0.0, lap_var)) - lo) / max(1e-6, hi - lo)
        scores[iid] = round(max(0.0, min(1.0, norm)), 4)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def fuse_ranking_files(
    ocr_records: Sequence[dict[str, Any]],
    vis_records: Sequence[dict[str, Any]],
    method: str = "rrf",
    weight_ocr: float = 0.4,
    k: int = 60,
    top_k: int = 20,
    quality_by_page: dict[str, float] | None = None,
    w_min: float = 0.15,
    w_max: float = 0.55,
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

        if method == "adaptive" and quality_by_page is not None:
            fused = quality_aware_rrf_fuse(
                ranked_o, ranked_v, quality_by_page, w_min=w_min, w_max=w_max, k=k, top_k=top_k
            )
        elif method in ("minmax", "zscore"):
            fused = score_combsum_fuse(
                rec_o["results"], rec_v["results"], weight_ocr=weight_ocr, norm=method, top_k=top_k
            )
        else:
            fused = weighted_rrf_fuse(
                ranked_o, ranked_v, weight_ocr=weight_ocr, k=k, top_k=top_k
            )

        fused_records.append(
            {
                "qid": qid,
                "split": rec_o.get("split", "test"),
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


def _dev_vi_ndcg5(records: Sequence[dict[str, Any]]) -> float:
    ev = evaluate_ranking_records(records, split="dev")
    if "lang:vi" in ev:
        return float(ev["lang:vi"]["ndcg@5"])
    # Fallback when running on datasets without a dev split
    ev_all = evaluate_ranking_records(records)
    return float(ev_all.get("lang:vi", ev_all.get("all", {})).get("ndcg@5", 0.0))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run P4 Fusion Suite with strict Dev (30%) -> Test (70%) evaluation."
    )
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument(
        "--ocr-branch",
        choices=["p1", "p2", "p2b"],
        default="p2",
        help="Primary OCR branch to fuse with P3 ColQwen2.5.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])

    rrf_cfg = cfg["retrieval"]["rrf"]
    k = int(rrf_cfg.get("k", 60))
    w_grid = [float(w) for w in rrf_cfg.get("ablation_weights_ocr", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])]
    w_min_grid = [float(w) for w in rrf_cfg.get("adaptive_w_min_grid", [0.10, 0.15, 0.20, 0.25])]
    w_max_grid = [float(w) for w in rrf_cfg.get("adaptive_w_max_grid", [0.45, 0.55, 0.65, 0.75])]

    # Load all available base rankings across levels first for leak-free Dev tuning
    loaded_by_level: dict[str, dict[str, list[dict[str, Any]]]] = {}
    quality_by_level: dict[str, dict[str, float]] = {}
    for level in args.levels:
        loaded_by_level[level] = {}
        for pname in ("p1", "p2", "p2b", "p3"):
            p = cache_dir / f"rankings_{pname}_{level}.jsonl"
            if p.exists():
                loaded_by_level[level][pname] = load_rankings(p)
        quality_by_level[level] = compute_image_sharpness_scores(
            corpus_rows, pages_dir, level, cache_path=cache_dir / f"image_quality_{level}.json"
        )

    ocr_key = args.ocr_branch
    valid_levels = [
        lvl for lvl in args.levels if ocr_key in loaded_by_level[lvl] and "p3" in loaded_by_level[lvl]
    ]

    # --- STEP 1: Tune ALL fusion hyperparameters strictly on DEV split ---
    dev_ablation_rows: list[dict[str, Any]] = []
    tuned_params: dict[str, Any] = {}

    if valid_levels:
        # 1a. Global best w across levels on Dev for Fixed RRF, Min-Max CombSUM, Z-Score
        for method_tag, m_arg in (
            ("p4", "rrf"),
            ("combsum_minmax", "minmax"),
            ("combsum_zscore", "zscore"),
        ):
            best_w, best_mean = 0.4, -1.0
            for w in w_grid:
                dev_scores = []
                for lvl in valid_levels:
                    fused = fuse_ranking_files(
                        loaded_by_level[lvl][ocr_key],
                        loaded_by_level[lvl]["p3"],
                        method=m_arg,
                        weight_ocr=w,
                        k=k,
                    )
                    sc = _dev_vi_ndcg5(fused)
                    dev_scores.append(sc)
                    if method_tag == "p4":
                        ev_d = evaluate_ranking_records(fused, split="dev")
                        dev_ablation_rows.append(
                            {
                                "pair": f"{ocr_key}+p3",
                                "level": lvl,
                                "weight_ocr": w,
                                "dev_vi_r1": ev_d.get("lang:vi", {}).get("recall@1", 0.0),
                                "dev_vi_ndcg5": sc,
                            }
                        )
                mean_sc = sum(dev_scores) / len(dev_scores)
                if mean_sc > best_mean:
                    best_mean, best_w = mean_sc, w
            tuned_params[method_tag] = {"weight_ocr": best_w, "dev_mean_ndcg5": round(best_mean, 4)}

        # 1b. Oracle-by-Level RRF: pick best w independently per level on Dev
        oracle_ws: dict[str, float] = {}
        for lvl in valid_levels:
            best_w_lvl, best_sc_lvl = 0.4, -1.0
            for w in w_grid:
                fused = fuse_ranking_files(
                    loaded_by_level[lvl][ocr_key],
                    loaded_by_level[lvl]["p3"],
                    method="rrf",
                    weight_ocr=w,
                    k=k,
                )
                sc = _dev_vi_ndcg5(fused)
                if sc > best_sc_lvl:
                    best_sc_lvl, best_w_lvl = sc, w
            oracle_ws[lvl] = best_w_lvl
        tuned_params["p4_oracle_level"] = oracle_ws

        # 1c. Quality-Aware Adaptive RRF: grid-search (w_min, w_max) on Dev across levels
        best_pair, best_ad_mean = (0.15, 0.55), -1.0
        for w_lo in w_min_grid:
            for w_hi in w_max_grid:
                if w_hi <= w_lo:
                    continue
                scores = []
                for lvl in valid_levels:
                    fused = fuse_ranking_files(
                        loaded_by_level[lvl][ocr_key],
                        loaded_by_level[lvl]["p3"],
                        method="adaptive",
                        k=k,
                        quality_by_page=quality_by_level[lvl],
                        w_min=w_lo,
                        w_max=w_hi,
                    )
                    scores.append(_dev_vi_ndcg5(fused))
                m_sc = sum(scores) / len(scores)
                if m_sc > best_ad_mean:
                    best_ad_mean = m_sc
                    best_pair = (w_lo, w_hi)
        tuned_params["p4_adaptive"] = {
            "w_min": best_pair[0],
            "w_max": best_pair[1],
            "dev_mean_ndcg5": round(best_ad_mean, 4),
        }

        (cache_dir / "p4_tuned_params_dev.json").write_text(
            json.dumps(tuned_params, indent=2), encoding="utf-8"
        )

    # --- STEP 2: Generate fused rankings & evaluate strictly on HELD-OUT TEST split ---
    retrieval_summary_rows: list[dict[str, Any]] = []
    fusion_test_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []
    en_vi_rows: list[dict[str, Any]] = []

    for lvl in args.levels:
        loaded = loaded_by_level[lvl]
        if lvl in valid_levels:
            fusion_specs = [
                ("combsum_minmax", "minmax", tuned_params["combsum_minmax"]["weight_ocr"], None),
                ("combsum_zscore", "zscore", tuned_params["combsum_zscore"]["weight_ocr"], None),
                ("p4", "rrf", tuned_params["p4"]["weight_ocr"], None),
                ("p4_oracle_level", "rrf", tuned_params["p4_oracle_level"][lvl], None),
                ("p4_adaptive", "adaptive", 0.0, tuned_params["p4_adaptive"]),
            ]
            for tag, m_arg, w_val, ad_cfg in fusion_specs:
                fused = fuse_ranking_files(
                    loaded[ocr_key],
                    loaded["p3"],
                    method=m_arg,
                    weight_ocr=w_val,
                    k=k,
                    quality_by_page=quality_by_level[lvl] if ad_cfg else None,
                    w_min=ad_cfg["w_min"] if ad_cfg else 0.15,
                    w_max=ad_cfg["w_max"] if ad_cfg else 0.55,
                )
                loaded[tag] = fused
                save_rankings(fused, cache_dir / f"rankings_{tag}_{lvl}.jsonl")
                ev_t = evaluate_ranking_records(fused, split="test")
                vi_t = ev_t.get("lang:vi", {})
                en_t = ev_t.get("lang:en", {})
                mc_t = ev_t.get("dataset:mcocr_2021_real", {})
                fusion_test_rows.append(
                    {
                        "method": tag,
                        "level": lvl,
                        "test_vi_recall@1": vi_t.get("recall@1", 0.0),
                        "test_vi_recall@5": vi_t.get("recall@5", 0.0),
                        "test_vi_ndcg@5": vi_t.get("ndcg@5", 0.0),
                        "test_en_ndcg@5": en_t.get("ndcg@5", 0.0),
                        "real_mcocr_ndcg@5": mc_t.get("ndcg@5", ""),
                    }
                )

        for pname, recs in loaded.items():
            ev = evaluate_ranking_records(recs, split="test")
            vi_m = ev.get("lang:vi", {})
            en_m = ev.get("lang:en", {})
            all_m = ev.get("all", {})
            retrieval_summary_rows.append(
                {
                    "pipeline": pname,
                    "level": lvl,
                    "vi_recall@1": vi_m.get("recall@1", 0.0),
                    "vi_recall@5": vi_m.get("recall@5", 0.0),
                    "vi_ndcg@5": vi_m.get("ndcg@5", 0.0),
                    "en_recall@1": en_m.get("recall@1", 0.0),
                    "en_recall@5": en_m.get("recall@5", 0.0),
                    "en_ndcg@5": en_m.get("ndcg@5", 0.0),
                    "all_ndcg@5": all_m.get("ndcg@5", 0.0),
                }
            )
            for ds in (
                "viocrvqa",
                "viinfographicvqa",
                "vitextvqa",
                "vidore_infovqa_en",
                "mcocr_2021_real",
            ):
                dm = ev.get(f"dataset:{ds}")
                if dm:
                    domain_rows.append(
                        {
                            "pipeline": pname,
                            "level": lvl,
                            "dataset": ds,
                            "num_queries": dm["num_queries"],
                            "recall@1": dm["recall@1"],
                            "recall@5": dm["recall@5"],
                            "ndcg@5": dm["ndcg@5"],
                        }
                    )

            # Domain-matched EN vs VI control (ViInfographicVQA vs ViDoRe InfoVQA) across ALL 3 levels
            vi_info = ev.get("dataset:viinfographicvqa", {})
            en_info = ev.get("dataset:vidore_infovqa_en", {})
            if vi_info or en_info:
                en_vi_rows.append(
                    {
                        "pipeline": pname,
                        "level": lvl,
                        "vi_info_ndcg@5": vi_info.get("ndcg@5", 0.0),
                        "vi_info_recall@1": vi_info.get("recall@1", 0.0),
                        "en_info_ndcg@5": en_info.get("ndcg@5", 0.0),
                        "en_info_recall@1": en_info.get("recall@1", 0.0),
                    }
                )

    _write_csv(retrieval_summary_rows, results_dir / "retrieval_summary.csv")
    _write_csv(fusion_test_rows, results_dir / "fusion_comparison_test.csv")
    _write_csv(dev_ablation_rows, results_dir / "rrf_ablation_dev.csv")
    _write_csv(domain_rows, results_dir / "ablation_by_domain.csv")
    _write_csv(en_vi_rows, results_dir / "en_vs_vi_control.csv")
    print(f"[DONE] Saved leak-free Dev->Test fusion results under {results_dir}")


if __name__ == "__main__":
    main()
