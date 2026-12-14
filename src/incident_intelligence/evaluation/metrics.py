"""
Deterministic information retrieval evaluation metrics.

Provides pure-Python metrics runnable offline without LLM-as-judge calls:
  - precision_at_k
  - recall_at_k
  - mean_reciprocal_rank (MRR)
  - ndcg_at_k (Normalized Discounted Cumulative Gain)
  - evaluate_retrieval_batch
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class RetrievalReport:
    """Aggregated retrieval metrics across a benchmark query set."""

    queries_evaluated: int
    k: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be greater than zero")


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of top-k retrieved IDs that are relevant."""
    _validate_k(k)
    rel = set(relevant_ids)
    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in rel)
    return hits / len(top_k)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of all relevant IDs retrieved inside the top-k cutoff."""
    _validate_k(k)
    rel = set(relevant_ids)
    if not rel:
        return 1.0
    top_k = set(retrieved_ids[:k])
    return sum(1 for doc_id in rel if doc_id in top_k) / len(rel)


def mean_reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    """Reciprocal of the 1-based rank of the first relevant document (0.0 if absent)."""
    rel = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Binary Normalized Discounted Cumulative Gain at rank cutoff k."""
    _validate_k(k)
    rel = set(relevant_ids)
    if not rel:
        return 1.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved_ids[:k], start=1)
        if doc_id in rel
    )
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval_batch(
    samples: Sequence[tuple[Sequence[str], Iterable[str]]],
    *,
    k: int = 3,
) -> RetrievalReport:
    """Compute macro-averaged retrieval metrics over (retrieved_ids, relevant_ids) pairs."""
    _validate_k(k)
    if not samples:
        return RetrievalReport(
            queries_evaluated=0,
            k=k,
            precision_at_k=0.0,
            recall_at_k=0.0,
            mrr=0.0,
            ndcg_at_k=0.0,
        )

    n = len(samples)
    total_p = sum(precision_at_k(ret, rel, k) for ret, rel in samples)
    total_r = sum(recall_at_k(ret, rel, k) for ret, rel in samples)
    total_mrr = sum(mean_reciprocal_rank(ret, rel) for ret, rel in samples)
    total_ndcg = sum(ndcg_at_k(ret, rel, k) for ret, rel in samples)

    return RetrievalReport(
        queries_evaluated=n,
        k=k,
        precision_at_k=round(total_p / n, 4),
        recall_at_k=round(total_r / n, 4),
        mrr=round(total_mrr / n, 4),
        ndcg_at_k=round(total_ndcg / n, 4),
    )
