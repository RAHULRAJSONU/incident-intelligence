
"""Reciprocal Rank Fusion for combining retrieval rankings."""

from collections import defaultdict
from typing import Any


def reciprocal_rank_fusion(
    rankings: list[list[dict[str, Any]]],
    *,
    rank_constant: int = 60,
    top_k: int = 10,
    id_key: str = "chunk_id",
) -> list[dict[str, Any]]:
    """Fuse ranked result lists using Reciprocal Rank Fusion.

    Each ranking must be ordered best-first and contain dictionaries
    with a stable identifier under `id_key`.

    RRF score = sum(1 / (rank_constant + rank))
    where rank is 1-based.
    """

    if rank_constant < 0:
        raise ValueError("rank_constant must be >= 0")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    fused_scores: dict[str, float] = defaultdict(float)
    documents: dict[str, dict[str, Any]] = {}

    for ranking in rankings:
        seen_in_ranking: set[str] = set()

        for rank, document in enumerate(ranking, start=1):
            document_id = document.get(id_key)

            if document_id is None:
                raise ValueError(
                    f"Document missing identifier field: {id_key}"
                )

            document_id = str(document_id)

            # Prevent duplicate chunks in one ranking from
            # artificially inflating their fusion score.
            if document_id in seen_in_ranking:
                continue

            seen_in_ranking.add(document_id)

            fused_scores[document_id] += (
                1.0 / (rank_constant + rank)
            )

            # Preserve original document metadata and content.
            documents.setdefault(document_id, document.copy())

    fused_results = []

    for document_id, score in fused_scores.items():
        document = documents[document_id].copy()
        document["rrf_score"] = score
        fused_results.append(document)

    fused_results.sort(
        key=lambda document: document["rrf_score"],
        reverse=True,
    )

    return fused_results[:top_k]
