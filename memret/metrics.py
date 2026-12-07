"""Retrieval metrics.

All functions take a ranked list of ids and a set of relevant ids.

* recall_any@k - at least one relevant item in the top k (enough for
  single-evidence questions)
* recall_all@k - every relevant item in the top k (what multi-session
  questions need: missing one session means the answer cannot be built)
* ndcg@k - binary-relevance NDCG, rewards ranking evidence higher
* mrr - reciprocal rank of the first relevant item
"""

from __future__ import annotations

import math
from typing import Sequence


def recall_any(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return float(any(r in relevant for r in ranked[:k]))


def recall_all(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    return float(relevant.issubset(set(ranked[:k])))


def recall_frac(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant items found in the top k."""
    if not relevant:
        return 1.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def ndcg(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(ranked[:k]) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


def mrr(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked):
        if r in relevant:
            return 1.0 / (i + 1)
    return 0.0
