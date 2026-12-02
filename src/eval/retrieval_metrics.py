"""Page-level retrieval evaluation metrics: Recall@1, Recall@5, and NDCG@5."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

PageKey = tuple[str, int]  # (doc_id, page_num)


def recall_at_k(
    ranked_pages: Sequence[PageKey], gold_pages: Iterable[PageKey], k: int
) -> float:
    gold_set = set(gold_pages)
    if not gold_set:
        return 0.0
    top_k = set(ranked_pages[:k])
    return len(top_k & gold_set) / float(len(gold_set))


def hit_at_k(
    ranked_pages: Sequence[PageKey], gold_pages: Iterable[PageKey], k: int
) -> float:
    gold_set = set(gold_pages)
    if not gold_set:
        return 0.0
    return 1.0 if any(p in gold_set for p in ranked_pages[:k]) else 0.0


def ndcg_at_k(
    ranked_pages: Sequence[PageKey], gold_pages: Iterable[PageKey], k: int
) -> float:
    gold_set = set(gold_pages)
    if not gold_set:
        return 0.0

    dcg = 0.0
    for idx, page in enumerate(ranked_pages[:k], start=1):
        if page in gold_set:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rankings(
    predictions: dict[str, Sequence[PageKey]],
    ground_truth: dict[str, Sequence[PageKey]],
) -> dict[str, float]:
    """Compute macro-averaged Recall@1, Recall@5, and NDCG@5 across queries."""
    qids = [q for q in ground_truth if q in predictions]
    if not qids:
        return {"recall@1": 0.0, "recall@5": 0.0, "ndcg@5": 0.0, "num_queries": 0}

    r1 = sum(recall_at_k(predictions[q], ground_truth[q], 1) for q in qids) / len(qids)
    r5 = sum(recall_at_k(predictions[q], ground_truth[q], 5) for q in qids) / len(qids)
    n5 = sum(ndcg_at_k(predictions[q], ground_truth[q], 5) for q in qids) / len(qids)
    return {
        "recall@1": round(r1, 4),
        "recall@5": round(r5, 4),
        "ndcg@5": round(n5, 4),
        "num_queries": len(qids),
    }
