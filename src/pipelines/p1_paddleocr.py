"""Pipeline P1: Traditional OCR Baseline (PaddleOCR + BGE-M3) + Vietnamese DER analysis.

Features:
  - Resumable per-image OCR caching under artifacts_cache/ocr_p1/{level}/{image_id}.json
  - Compatible with both PaddleOCR v2.x (`ocr()`) and v3.x (`predict()`) APIs
  - Computes Vietnamese Diacritic Error Rate (DER) between Clean and Mild/Severe OCR
  - Encodes OCR text with BGE-M3 and outputs unified page-level rankings JSONL

Usage:
    python -m src.pipelines.p1_paddleocr --config configs/experiment.yaml --levels clean mild severe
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


def _extract_paddle_text(result: Any) -> str:
    """Extract ordered text lines from PaddleOCR v2 or v3 output."""
    if not result:
        return ""

    # PaddleOCR v3.x (`predict()` returns list of dict-like OCRResult objects with rec_texts)
    if isinstance(result, list) and result and isinstance(result[0], dict):
        lines: list[str] = []
        for page in result:
            rec_texts = page.get("rec_texts") or []
            lines.extend(str(t).strip() for t in rec_texts if str(t).strip())
        return "\n".join(lines)

    # PaddleOCR v3.x OCRResult object with .get or attribute access
    if isinstance(result, list) and result and hasattr(result[0], "get"):
        lines = []
        for page in result:
            rec_texts = page.get("rec_texts", [])
            lines.extend(str(t).strip() for t in rec_texts if str(t).strip())
        return "\n".join(lines)

    # PaddleOCR v2.x (`ocr()` returns [ [ [box, (text, conf)], ... ] ])
    lines = []
    for block in result:
        if not block:
            continue
        for item in block:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                txt_conf = item[1]
                if isinstance(txt_conf, (list, tuple)) and txt_conf:
                    t = str(txt_conf[0]).strip()
                    if t:
                        lines.append(t)
    return "\n".join(lines)


class PaddleOCRWrapper:
    """Thin wrapper supporting both PaddleOCR v2.x and v3.x (disables buggy oneDNN PIR)."""

    def __init__(self, lang: str = "vi", use_gpu: bool = False) -> None:
        import os
        import sys
        import types

        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        if use_gpu:
            # Keep VRAM bounded across dynamic infographic resolutions to prevent
            # Windows WDDM spillover to shared system RAM (100x slowdown).
            os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
            # Load Paddle's CUDA DLLs before paddlex/modelscope, and prevent
            # modelscope's logger from dragging PyTorch's CUDA DLLs into the
            # same Windows process (which causes WinError 127 on cuBLAS/cuDNN).
            import paddle  # noqa: F401

            if (
                "torch" not in sys.modules
                and "modelscope.utils.torch_utils" not in sys.modules
            ):
                _ms_stub = types.ModuleType("modelscope.utils.torch_utils")
                _ms_stub.is_dist = lambda: False
                _ms_stub.is_master = lambda: True
                sys.modules["modelscope.utils.torch_utils"] = _ms_stub
        from paddleocr import PaddleOCR

        self.lang = lang
        try:
            # PaddleOCR v3.x signature (disable oneDNN/MKLDNN to avoid PIR DoubleAttribute crash)
            kwargs: dict[str, Any] = {
                "lang": lang,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
                "enable_mkldnn": False,
            }
            if use_gpu:
                kwargs["device"] = "gpu"
            self.engine = PaddleOCR(**kwargs)
            self._v3 = hasattr(self.engine, "predict")
        except TypeError:
            # PaddleOCR v2.x signature
            self.engine = PaddleOCR(
                lang=lang,
                use_angle_cls=True,
                use_gpu=use_gpu,
                enable_mkldnn=False,
                show_log=False,
            )
            self._v3 = False

    def read_image(self, image_path: Path) -> str:
        if self._v3:
            res = self.engine.predict(str(image_path))
        else:
            res = self.engine.ocr(str(image_path), cls=True)
        return _extract_paddle_text(res)


def run_ocr_for_level(
    corpus_rows: list[dict[str, Any]],
    pages_dir: Path,
    cache_dir: Path,
    level: str,
    use_gpu: bool = False,
    limit: int | None = None,
    engines: dict[str, PaddleOCRWrapper] | None = None,
) -> tuple[dict[str, str], dict[str, float]]:
    level_cache = cache_dir / "ocr_p1" / level
    level_cache.mkdir(parents=True, exist_ok=True)

    rows = corpus_rows[:limit] if limit else corpus_rows
    texts: dict[str, str] = {}
    ocr_times: list[float] = []
    if engines is None:
        engines = {}

    processed_gpu = 0
    for row in tqdm(rows, desc=f"P1 PaddleOCR [{level}]"):
        iid = row["image_id"]
        cache_file = level_cache / f"{iid}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            texts[iid] = cached["text"]
            ocr_times.append(float(cached.get("elapsed_sec", 0.0)))
            continue

        lang = "vi" if row["language"] == "vi" else "en"
        if lang not in engines:
            engines[lang] = PaddleOCRWrapper(lang=lang, use_gpu=use_gpu)

        img_path = resolve_image_path(row, pages_dir, level)
        t0 = time.perf_counter()
        ok = True
        try:
            text = engines[lang].read_image(img_path)
        except Exception as exc:
            print(f"[WARN] PaddleOCR failed on {img_path}: {exc}")
            text = ""
            ok = False
        elapsed = time.perf_counter() - t0

        if use_gpu:
            processed_gpu += 1
            if processed_gpu % 25 == 0:
                try:
                    import paddle

                    paddle.device.cuda.empty_cache()
                except Exception:
                    pass

        if ok:
            import os

            tmp_file = level_cache / f"{iid}.json.tmp.{os.getpid()}"
            tmp_file.write_text(
                json.dumps(
                    {
                        "image_id": iid,
                        "level": level,
                        "language": row["language"],
                        "source_dataset": row["source_dataset"],
                        "elapsed_sec": round(elapsed, 4),
                        "text": text,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_file, cache_file)
        texts[iid] = text
        ocr_times.append(elapsed)

    stats = {
        "ocr_total_sec": round(sum(ocr_times), 3),
        "ocr_sec_per_image": round(sum(ocr_times) / max(1, len(ocr_times)), 4),
        "empty_ocr_pages": sum(1 for t in texts.values() if not t.strip()),
    }
    return texts, stats


def compute_der_summary(
    corpus_rows: list[dict[str, Any]],
    clean_texts: dict[str, str],
    degraded_texts_by_level: dict[str, dict[str, str]],
    out_csv: Path,
) -> list[dict[str, Any]]:
    """Compute Vietnamese OCR quality metrics (CER, WER, CER no-diacritics, DER) vs Clean."""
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
                    "pipeline": "p1_paddleocr",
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
                    "pipeline": "p1_paddleocr",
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
    parser = argparse.ArgumentParser(description="Run Pipeline P1 (PaddleOCR + BGE-M3).")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--levels", nargs="+", default=["clean", "mild", "severe"]
    )
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--ocr-only", action="store_true")
    parser.add_argument("--device", default=None, help="Device for BGE-M3 (cuda/cpu).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pages_dir = Path(cfg["paths"]["pages_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])

    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])

    texts_by_level: dict[str, dict[str, str]] = {}
    ocr_stats_by_level: dict[str, dict[str, float]] = {}
    shared_engines: dict[str, PaddleOCRWrapper] = {}

    for level in args.levels:
        texts, stats = run_ocr_for_level(
            corpus_rows=corpus_rows,
            pages_dir=pages_dir,
            cache_dir=cache_dir,
            level=level,
            use_gpu=args.use_gpu,
            limit=args.limit,
            engines=shared_engines,
        )
        texts_by_level[level] = texts
        ocr_stats_by_level[level] = stats
        print(f"[P1 OCR {level}] {stats}")

    if "clean" in texts_by_level:
        deg = {k: v for k, v in texts_by_level.items() if k != "clean"}
        if deg:
            der_rows = compute_der_summary(
                corpus_rows,
                texts_by_level["clean"],
                deg,
                results_dir / "der_p1_summary.csv",
            )
            print("[P1 DER Summary]", der_rows)

    if args.ocr_only:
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
        rank_path = cache_dir / f"rankings_p1_{level}.jsonl"
        save_rankings(records, rank_path)

        metrics = evaluate_ranking_records(records)
        meta = {
            "pipeline": "p1_paddleocr",
            "level": level,
            "ocr_stats": ocr_stats_by_level[level],
            "retrieval_timing": ret_timing,
            "metrics": metrics,
        }
        (cache_dir / f"metrics_p1_{level}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[P1 Retrieval {level}] -> {rank_path}")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
