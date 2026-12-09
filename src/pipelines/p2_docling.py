"""Pipeline P2: Layout-Aware OCR (Docling Image -> Markdown + BGE-M3) + DER analysis.

Features:
  - Resumable per-image Markdown caching under artifacts_cache/md_p2/{level}/{image_id}.json
  - Converts each page image via Docling DocumentConverter (InputFormat.IMAGE) to Markdown
  - Computes Vietnamese DER (Mild/Severe vs Clean) for direct comparison with P1
  - Encodes Markdown chunks with BGE-M3 and saves unified page-level rankings JSONL

Usage:
    python -m src.pipelines.p2_docling --config configs/experiment.yaml --levels clean mild severe
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.eval.qa_metrics import ocr_quality_metrics
from src.pipelines.common import (
    BGEM3Retriever,
    evaluate_ranking_records,
    load_config,
    load_corpus,
    load_qa,
    resolve_image_path,
    save_rankings,
)


def _create_docling_converter() -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, ImageFormatOption

    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_ocr = True
    pipeline_opts.do_table_structure = True
    try:
        from docling.datamodel.pipeline_options import OcrMode, RapidOcrOptions

        pipeline_opts.ocr_options = RapidOcrOptions(
            lang=["vi"],
            mode=OcrMode.FULL_PAGE,
        )
    except Exception:
        try:
            from docling.datamodel.pipeline_options import RapidOcrOptions

            pipeline_opts.ocr_options = RapidOcrOptions(lang=["vi"])
        except Exception:
            pass

    return DocumentConverter(
        format_options={
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_opts)
        }
    )


def run_docling_for_level(
    corpus_rows: list[dict[str, Any]],
    pages_dir: Path,
    cache_dir: Path,
    level: str,
    limit: int | None = None,
) -> tuple[dict[str, str], dict[str, float]]:
    level_cache = cache_dir / "md_p2" / level
    level_cache.mkdir(parents=True, exist_ok=True)

    rows = corpus_rows[:limit] if limit else corpus_rows
    texts: dict[str, str] = {}
    times: list[float] = []
    converter = None

    for row in tqdm(rows, desc=f"P2 Docling [{level}]"):
        iid = row["image_id"]
        cache_file = level_cache / f"{iid}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            texts[iid] = cached["markdown"]
            times.append(float(cached.get("elapsed_sec", 0.0)))
            continue

        if converter is None:
            converter = _create_docling_converter()

        img_path = resolve_image_path(row, pages_dir, level)
        t0 = time.perf_counter()
        try:
            res = converter.convert(str(img_path))
            md = res.document.export_to_markdown()
        except Exception as exc:
            print(f"[WARN] Docling failed on {img_path}: {exc}")
            md = ""
        elapsed = time.perf_counter() - t0

        cache_file.write_text(
            json.dumps(
                {
                    "image_id": iid,
                    "level": level,
                    "language": row["language"],
                    "source_dataset": row["source_dataset"],
                    "elapsed_sec": round(elapsed, 4),
                    "markdown": md,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        texts[iid] = md
        times.append(elapsed)

    stats = {
        "docling_total_sec": round(sum(times), 3),
        "docling_sec_per_image": round(sum(times) / max(1, len(times)), 4),
        "empty_md_pages": sum(1 for t in texts.values() if not t.strip()),
    }
    return texts, stats


def compute_der_summary_p2(
    corpus_rows: list[dict[str, Any]],
    clean_texts: dict[str, str],
    degraded_texts_by_level: dict[str, dict[str, str]],
    out_csv: Path,
) -> list[dict[str, Any]]:
    vi_rows = [r for r in corpus_rows if r["language"] == "vi"]
    summary_rows: list[dict[str, Any]] = []

    for level, deg_texts in degraded_texts_by_level.items():
        by_ds: dict[str, list[dict[str, float]]] = {}
        all_scores: list[dict[str, float]] = []
        for r in vi_rows:
            iid = r["image_id"]
            ref = clean_texts.get(iid, "")
            hyp = deg_texts.get(iid, "")
            if not ref.strip():
                continue
            m = ocr_quality_metrics(ref, hyp)
            by_ds.setdefault(r["source_dataset"], []).append(m)
            all_scores.append(m)

        for ds, vals in sorted(by_ds.items()):
            summary_rows.append(
                {
                    "pipeline": "p2_docling",
                    "level": level,
                    "scope": ds,
                    "num_images": len(vals),
                    "mean_cer": round(sum(x["cer"] for x in vals) / len(vals), 4),
                    "mean_wer": round(sum(x["wer"] for x in vals) / len(vals), 4),
                    "mean_cer_no_diacritics": round(
                        sum(x["cer_no_diacritics"] for x in vals) / len(vals), 4
                    ),
                    "mean_der": round(sum(x["der"] for x in vals) / len(vals), 4),
                }
            )
        if all_scores:
            summary_rows.append(
                {
                    "pipeline": "p2_docling",
                    "level": level,
                    "scope": "all_vi",
                    "num_images": len(all_scores),
                    "mean_cer": round(sum(x["cer"] for x in all_scores) / len(all_scores), 4),
                    "mean_wer": round(sum(x["wer"] for x in all_scores) / len(all_scores), 4),
                    "mean_cer_no_diacritics": round(
                        sum(x["cer_no_diacritics"] for x in all_scores) / len(all_scores), 4
                    ),
                    "mean_der": round(sum(x["der"] for x in all_scores) / len(all_scores), 4),
                }
            )

    if summary_rows:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pipeline P2 (Docling + BGE-M3).")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--parse-only", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pages_dir = Path(cfg["paths"]["pages_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])

    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])

    texts_by_level: dict[str, dict[str, str]] = {}
    parse_stats: dict[str, dict[str, float]] = {}

    for level in args.levels:
        texts, stats = run_docling_for_level(
            corpus_rows=corpus_rows,
            pages_dir=pages_dir,
            cache_dir=cache_dir,
            level=level,
            limit=args.limit,
        )
        texts_by_level[level] = texts
        parse_stats[level] = stats
        print(f"[P2 Docling {level}] {stats}")

    if "clean" in texts_by_level:
        deg = {k: v for k, v in texts_by_level.items() if k != "clean"}
        if deg:
            der_rows = compute_der_summary_p2(
                corpus_rows,
                texts_by_level["clean"],
                deg,
                results_dir / "der_p2_summary.csv",
            )
            print("[P2 DER Summary]", der_rows)

    if args.parse_only:
        return

    retriever = BGEM3Retriever(
        model_name=cfg["retrieval"]["bge_model"],
        device=args.device,
        batch_size=args.batch_size,
    )
    active_corpus = corpus_rows[: args.limit] if args.limit else corpus_rows
    active_ids = {r["image_id"] for r in active_corpus}
    active_qa = [
        q for q in qa_rows if any(e in active_ids for e in q["evidence_images"])
    ]

    for level in args.levels:
        records, ret_timing = retriever.retrieve_page_level(
            corpus_rows=active_corpus,
            texts_by_image_id=texts_by_level[level],
            qa_rows=active_qa,
            chunk_size=384,
            chunk_overlap=64,
            top_k=20,
            within_language=True,
        )
        rank_path = cache_dir / f"rankings_p2_{level}.jsonl"
        save_rankings(records, rank_path)

        metrics = evaluate_ranking_records(records)
        meta = {
            "pipeline": "p2_docling",
            "level": level,
            "docling_stats": parse_stats[level],
            "retrieval_timing": ret_timing,
            "metrics": metrics,
        }
        (cache_dir / f"metrics_p2_{level}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[P2 Retrieval {level}] -> {rank_path}")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
