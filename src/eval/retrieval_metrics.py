"""Page-level retrieval evaluation metrics: Recall@1, Recall@5, NDCG@5, and significance tests."""

from __future__ import annotations

import math
import random
from typing import Hashable, Iterable, Sequence

PageKey = Hashable  # Supports image_id (str) or legacy (doc_id, page_num) tuples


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


def paired_bootstrap_pvalue(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    num_resamples: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided paired bootstrap test for difference in mean(scores_a) vs mean(scores_b)."""
    n = len(scores_a)
    if n == 0 or n != len(scores_b):
        return 1.0
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    obs = sum(diffs) / n
    if obs == 0.0:
        return 1.0

    rng = random.Random(seed)
    centered = [d - obs for d in diffs]
    extreme = 0
    for _ in range(num_resamples):
        sample_mean = sum(centered[rng.randrange(n)] for _ in range(n)) / n
        if abs(sample_mean) >= abs(obs):
            extreme += 1
    return round((extreme + 1) / float(num_resamples + 1), 5)
