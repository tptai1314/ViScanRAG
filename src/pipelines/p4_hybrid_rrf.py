"""Pipeline P4: Weighted Reciprocal Rank Fusion (RRF) combining P2 (Docling+BGE-M3) and P3 (ColQwen2)."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

PageKey = tuple[str, int]  # (doc_id, page_num)


def weighted_rrf_fuse(
    ranked_p2: Sequence[PageKey],
    ranked_p3: Sequence[PageKey],
    weight_p2: float = 0.4,
    k: int = 60,
    top_k: int = 5,
) -> list[tuple[PageKey, float]]:
    """Fuse two page-level ranked lists via weighted Reciprocal Rank Fusion.

    Score(p) = weight_p2 / (k + rank_p2(p)) + (1 - weight_p2) / (k + rank_p3(p))
    """
    weight_p3 = 1.0 - weight_p2
    scores: dict[PageKey, float] = defaultdict(float)

    for rank, page in enumerate(ranked_p2, start=1):
        scores[page] += weight_p2 / float(k + rank)

    for rank, page in enumerate(ranked_p3, start=1):
        scores[page] += weight_p3 / float(k + rank)

    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return fused[:top_k]
