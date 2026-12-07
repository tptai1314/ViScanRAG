"""Baseline B0 (Vietnamese BM25), GT-OCR Upper Bound, and Causal Diacritic-Stripping Ablation.

Implements three crucial diagnostic controls for ViScanRAG v2.0:
  1. B0 (`bm25`): Lexical BM25 retrieval (with Vietnamese word tokenization when
     `underthesea` or `pyvi` is available, falling back to Unicode NFC word tokens)
     over cached OCR text from P1/P2a/P2b.
  2. AB-D (`Clean-NoDiacritics`): Causal ablation that strips all Vietnamese diacritics
     from Clean OCR text and re-evaluates BOTH BM25 and BGE-M3 retrieval to directly
     measure the NDCG@5 drop caused purely by losing diacritics.
  3. UB (`gt_ocr_upper_bound`): Evaluates retrieval using ground-truth OCR text
     (when present in `benchmark_corpus.csv`, e.g., ViOCRVQA & MC-OCR 2021) to
     separate OCR recognition errors from dense/lexical retriever errors.

Usage:
    python -m src.pipelines.b0_bm25_and_ablations --config configs/experiment.yaml --source p1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from src.eval.qa_metrics import strip_vietnamese_diacritics
from src.pipelines.common import (
    BGEM3Retriever,
    evaluate_ranking_records,
    load_config,
    load_corpus,
    load_qa,
    save_rankings,
)

try:
    from underthesea import word_tokenize as vi_word_tokenize

    HAS_UNDERTHESEA = True
except Exception:
    HAS_UNDERTHESEA = False


def tokenize_text(text: str, language: str = "vi") -> list[str]:
    norm = unicodedata.normalize("NFC", text).lower().strip()
    if not norm:
        return []
    if language == "vi" and HAS_UNDERTHESEA:
        toks = vi_word_tokenize(norm, format="text").split()
        return [t for t in toks if re.search(r"[\w]", t)]
    return re.findall(r"[^\W_]+", norm)


class SimpleBM25:
    """Dependency-free exact Okapi BM25 retriever (Robertson & Zaragoza, 2009)."""

    def __init__(
        self,
        tokenized_docs: Sequence[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = sum(self.doc_lens) / max(1, self.n_docs)
        self.doc_tfs = [Counter(d) for d in tokenized_docs]

        df: dict[str, int] = defaultdict(int)
        for tf in self.doc_tfs:
            for term in tf:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_query(self, query_tokens: Sequence[str]) -> list[float]:
        scores = [0.0] * self.n_docs
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self.doc_tfs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1e-6, self.avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


def run_bm25_retrieval(
    corpus_rows: Sequence[dict[str, Any]],
    texts_by_image_id: dict[str, str],
    qa_rows: Sequence[dict[str, Any]],
    top_k: int = 20,
    strip_doc_diacritics: bool = False,
) -> list[dict[str, Any]]:
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in corpus_rows:
        by_ds[row["source_dataset"]].append(row)

    bm25_by_ds: dict[str, tuple[list[str], SimpleBM25]] = {}
    for ds, rows in by_ds.items():
        lang = rows[0]["language"]
        img_ids = [r["image_id"] for r in rows]
        tok_docs = []
        for r in rows:
            txt = texts_by_image_id.get(r["image_id"], "")
            if strip_doc_diacritics and lang == "vi":
                txt = strip_vietnamese_diacritics(txt)
            tok_docs.append(tokenize_text(txt, language=lang))
        bm25_by_ds[ds] = (img_ids, SimpleBM25(tok_docs))

    records: list[dict[str, Any]] = []
    for q in qa_rows:
        ds = q["source_dataset"]
        if ds not in bm25_by_ds:
            continue
        img_ids, bm25 = bm25_by_ds[ds]
        q_toks = tokenize_text(q["question"], language=q["language"])
        scores = bm25.score_query(q_toks)
        ranked = sorted(zip(img_ids, scores), key=lambda x: x[1], reverse=True)[:top_k]
        records.append(
            {
                "qid": q["qid"],
                "split": q.get("split", "test"),
                "source_dataset": ds,
                "language": q["language"],
                "evidence_images": q["evidence_images"],
                "results": [
                    {"image_id": iid, "score": round(float(sc), 6), "rank": rank}
                    for rank, (iid, sc) in enumerate(ranked, start=1)
                ],
            }
        )
    return records


def _load_ocr_cache(cache_dir: Path, source: str, level: str) -> dict[str, str]:
    sub_map = {
        "p1": ("ocr_p1", "text"),
        "p2": ("md_p2", "markdown"),
        "p2b": ("vlm_ocr_p2b", "text"),
    }
    folder, field = sub_map[source]
    lvl_dir = cache_dir / folder / level
    texts: dict[str, str] = {}
    if not lvl_dir.exists():
        return texts
    for p in lvl_dir.glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        texts[data["image_id"]] = data.get(field, "")
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BM25 baseline, GT-OCR upper bound, and Clean-NoDiacritics causal ablation."
    )
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--source", choices=["p1", "p2", "p2b"], default="p1")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--skip-dense-ablation", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])

    ablation_summary: list[dict[str, Any]] = []

    # 1. BM25 across degradation levels
    for level in args.levels:
        texts = _load_ocr_cache(cache_dir, args.source, level)
        if not texts:
            print(f"[SKIP] No cached OCR for {args.source}/{level}")
            continue
        recs = run_bm25_retrieval(corpus_rows, texts, qa_rows, top_k=20)
        save_rankings(recs, cache_dir / f"rankings_bm25_{args.source}_{level}.jsonl")
        ev = evaluate_ranking_records(recs, split="test")
        ablation_summary.append(
            {
                "experiment": f"bm25_{args.source}",
                "level": level,
                "vi_r1": ev.get("lang:vi", {}).get("recall@1", 0.0),
                "vi_ndcg5": ev.get("lang:vi", {}).get("ndcg@5", 0.0),
                "en_ndcg5": ev.get("lang:en", {}).get("ndcg@5", 0.0),
            }
        )

    # 2. Causal Diacritic-Stripping Ablation on Clean OCR (Clean vs Clean-NoDiacritics)
    clean_texts = _load_ocr_cache(cache_dir, args.source, "clean")
    if clean_texts:
        # BM25 stripped
        recs_bm25_nodia = run_bm25_retrieval(
            corpus_rows, clean_texts, qa_rows, top_k=20, strip_doc_diacritics=True
        )
        save_rankings(recs_bm25_nodia, cache_dir / f"rankings_bm25_{args.source}_clean_nodiacritics.jsonl")
        ev_bm = evaluate_ranking_records(recs_bm25_nodia, split="test")
        ablation_summary.append(
            {
                "experiment": f"bm25_{args.source}_no_diacritics",
                "level": "clean_nodiacritics",
                "vi_r1": ev_bm.get("lang:vi", {}).get("recall@1", 0.0),
                "vi_ndcg5": ev_bm.get("lang:vi", {}).get("ndcg@5", 0.0),
                "en_ndcg5": ev_bm.get("lang:en", {}).get("ndcg@5", 0.0),
            }
        )

        # BGE-M3 stripped
        if not args.skip_dense_ablation:
            retriever = BGEM3Retriever(model_name=cfg["retrieval"]["bge_model"], device=args.device)
            stripped_texts = {
                r["image_id"]: (
                    strip_vietnamese_diacritics(clean_texts.get(r["image_id"], ""))
                    if r["language"] == "vi"
                    else clean_texts.get(r["image_id"], "")
                )
                for r in corpus_rows
            }
            recs_bge_nodia, _ = retriever.retrieve_page_level(
                corpus_rows, stripped_texts, qa_rows, top_k=20, within_language=True
            )
            save_rankings(recs_bge_nodia, cache_dir / f"rankings_{args.source}_clean_nodiacritics.jsonl")
            ev_bge = evaluate_ranking_records(recs_bge_nodia, split="test")
            ablation_summary.append(
                {
                    "experiment": f"bge_{args.source}_no_diacritics",
                    "level": "clean_nodiacritics",
                    "vi_r1": ev_bge.get("lang:vi", {}).get("recall@1", 0.0),
                    "vi_ndcg5": ev_bge.get("lang:vi", {}).get("ndcg@5", 0.0),
                    "en_ndcg5": ev_bge.get("lang:en", {}).get("ndcg@5", 0.0),
                }
            )

    # 3. GT-OCR Upper Bound on subsets carrying gt_ocr_text (ViOCRVQA / MC-OCR 2021)
    gt_texts = {r["image_id"]: r.get("gt_ocr_text", "") for r in corpus_rows if r.get("gt_ocr_text")}
    if gt_texts:
        gt_ds = {r["source_dataset"] for r in corpus_rows if r["image_id"] in gt_texts}
        gt_corpus = [r for r in corpus_rows if r["source_dataset"] in gt_ds]
        gt_qa = [q for q in qa_rows if q["source_dataset"] in gt_ds]
        recs_gt_bm25 = run_bm25_retrieval(gt_corpus, gt_texts, gt_qa, top_k=20)
        ev_gt = evaluate_ranking_records(recs_gt_bm25, split="test")
        ablation_summary.append(
            {
                "experiment": "gt_ocr_upper_bound_bm25",
                "level": "gt_clean",
                "vi_r1": ev_gt.get("lang:vi", {}).get("recall@1", 0.0),
                "vi_ndcg5": ev_gt.get("lang:vi", {}).get("ndcg@5", 0.0),
                "en_ndcg5": 0.0,
            }
        )

    if ablation_summary:
        out_csv = results_dir / f"ablation_bm25_diacritics_{args.source}.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ablation_summary[0].keys()))
            w.writeheader()
            w.writerows(ablation_summary)
        print(f"[DONE] Saved BM25 & Diacritic-Stripping ablations -> {out_csv}")


if __name__ == "__main__":
    main()
