"""Shared utilities for ViScanRAG pipelines (P1-P4).

Provides:
  - Config, corpus manifest, and QA JSONL loaders
  - Image path resolution across clean / mild / severe degradation levels
  - Word-level overlapping text chunking
  - Dense BGE-M3 encoding with exact image-level max-pooling retrieval
  - Unified JSONL ranking I/O and domain/language-stratified evaluation
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from src.eval.retrieval_metrics import evaluate_rankings


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_corpus(corpus_csv: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(corpus_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["width"] = int(row["width"])
            row["height"] = int(row["height"])
            row["degrade"] = str(row.get("degrade", "True")).lower() == "true"
            rows.append(row)
    return rows


def load_qa(qa_jsonl: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(qa_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_image_path(
    corpus_row: dict[str, Any], pages_dir: str | Path, level: str
) -> Path:
    """Resolve the image path for a corpus item at degradation level clean/mild/severe[_sN].

    Real-world smartphone images (`degrade=False`, e.g. MC-OCR 2021) always resolve to
    their original unaltered image path regardless of `level`.
    """
    clean_path = Path(corpus_row["clean_image"])
    if level == "clean" or not corpus_row.get("degrade", True):
        return clean_path
    pages_root = Path(pages_dir)
    clean_root = pages_root / "clean"
    try:
        rel = clean_path.relative_to(clean_root)
    except ValueError:
        rel = Path(corpus_row["source_dataset"]) / clean_path.name
    return pages_root / level / rel


def chunk_text_words(
    text: str, chunk_size: int = 384, overlap: int = 64
) -> list[str]:
    """Split text into overlapping word chunks (approx 512 subword tokens for Vi)."""
    words = text.strip().split()
    if not words:
        return [""]
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
    return chunks


class BGEM3Retriever:
    """Dense BGE-M3 encoder with exact cosine similarity and image-level max-pooling."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        embs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 32,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(embs, dtype=np.float32)

    def retrieve_page_level(
        self,
        corpus_rows: Sequence[dict[str, Any]],
        texts_by_image_id: dict[str, str],
        qa_rows: Sequence[dict[str, Any]],
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        top_k: int = 20,
        within_language: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Encode document chunks & queries, returning top_k image-level rankings per query.

        When `within_language=True`, Vietnamese queries search over the 450 Vietnamese
        corpus images and English control queries search over the 100 English images,
        preventing cross-language pool contamination while keeping a unified schema.
        """
        t0 = time.perf_counter()
        chunk_texts: list[str] = []
        chunk_image_ids: list[str] = []
        image_lang: dict[str, str] = {}

        for row in corpus_rows:
            iid = row["image_id"]
            image_lang[iid] = row["language"]
            doc_text = texts_by_image_id.get(iid, "")
            chunks = chunk_text_words(doc_text, chunk_size, chunk_overlap)
            for ch in chunks:
                chunk_texts.append(ch)
                chunk_image_ids.append(iid)

        doc_embs = self.encode(chunk_texts)
        encode_docs_sec = time.perf_counter() - t0

        # Group chunk indices by image_id for fast max-pooling
        img_to_chunk_idxs: dict[str, list[int]] = defaultdict(list)
        for idx, iid in enumerate(chunk_image_ids):
            img_to_chunk_idxs[iid].append(idx)

        # Search within each dataset pool (500 imgs per domain) so EN vs VI comparisons
        # have strictly identical corpus size (N=500) and random-chance baseline.
        all_image_ids = [row["image_id"] for row in corpus_rows]
        by_ds_ids: dict[str, list[str]] = defaultdict(list)
        for row in corpus_rows:
            by_ds_ids[row["source_dataset"]].append(row["image_id"])

        t_q0 = time.perf_counter()
        query_texts = [q["question"] for q in qa_rows]
        query_embs = self.encode(query_texts)

        # Exact cosine similarity matrix: (num_queries, num_chunks)
        sim_matrix = query_embs @ doc_embs.T

        ranking_records: list[dict[str, Any]] = []
        for q_idx, q in enumerate(qa_rows):
            scores_row = sim_matrix[q_idx]
            cand_ids = (
                by_ds_ids[q["source_dataset"]] if within_language else all_image_ids
            )
            page_scores: list[tuple[str, float]] = []
            for iid in cand_ids:
                c_idxs = img_to_chunk_idxs[iid]
                best_score = float(np.max(scores_row[c_idxs]))
                page_scores.append((iid, best_score))

            page_scores.sort(key=lambda x: x[1], reverse=True)
            top_results = [
                {"image_id": iid, "score": round(sc, 6), "rank": rank}
                for rank, (iid, sc) in enumerate(page_scores[:top_k], start=1)
            ]
            ranking_records.append(
                {
                    "qid": q["qid"],
                    "split": q.get("split", "test"),
                    "source_dataset": q["source_dataset"],
                    "language": q["language"],
                    "evidence_images": q["evidence_images"],
                    "results": top_results,
                }
            )

        query_total_sec = time.perf_counter() - t_q0
        timing = {
            "embed_docs_sec": round(encode_docs_sec, 3),
            "embed_sec_per_image": round(encode_docs_sec / max(1, len(corpus_rows)), 4),
            "query_total_sec": round(query_total_sec, 3),
            "query_latency_ms": round(
                (query_total_sec / max(1, len(qa_rows))) * 1000.0, 2
            ),
            "num_chunks": len(chunk_texts),
        }
        return ranking_records, timing


def save_rankings(records: Sequence[dict[str, Any]], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_rankings(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def evaluate_ranking_records(
    records: Sequence[dict[str, Any]],
    split: str | None = None,
) -> dict[str, dict[str, float]]:
    """Compute overall VI, overall EN, per-dataset, and all-query retrieval metrics.

    Pass `split='dev'` or `split='test'` to restrict evaluation strictly to that split.
    """
    preds: dict[str, list[str]] = {}
    golds: dict[str, list[str]] = {}
    groups: dict[str, list[str]] = defaultdict(list)

    for rec in records:
        if split is not None and rec.get("split", "test") != split:
            continue
        qid = rec["qid"]
        preds[qid] = [item["image_id"] for item in rec["results"]]
        golds[qid] = list(rec["evidence_images"])
        groups["all"].append(qid)
        groups[f"lang:{rec['language']}"].append(qid)
        groups[f"dataset:{rec['source_dataset']}"].append(qid)

    summary: dict[str, dict[str, float]] = {}
    for group_name, qids in sorted(groups.items()):
        sub_p = {q: preds[q] for q in qids}
        sub_g = {q: golds[q] for q in qids}
        summary[group_name] = evaluate_rankings(sub_p, sub_g)
    return summary
