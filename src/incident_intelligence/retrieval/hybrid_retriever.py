
"""Hybrid dense + lexical retrieval with Reciprocal Rank Fusion."""

from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from incident_intelligence.retrieval.lexical_store import lexical_search
from incident_intelligence.retrieval.rrf import reciprocal_rank_fusion


async def hybrid_search(
    vector_store: Any,
    async_engine: AsyncEngine,
    query: str,
    *,
    candidate_k: int = 40,
    top_k: int = 10,
    rank_constant: int = 60,
) -> list[dict[str, Any]]:
    """Retrieve and fuse dense and lexical candidate rankings."""

    if not query.strip():
        return []

    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than zero")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    # Dense retrieval
    dense_documents = await vector_store.asimilarity_search(
        query,
        k=candidate_k,
    )

    dense_results: list[dict[str, Any]] = []

    for document in dense_documents:
        metadata = dict(document.metadata or {})

        chunk_id = (
            getattr(document, "id", None)
            or metadata.get("langchain_id")
            or metadata.get("id")
        )

        if chunk_id is None:
            raise ValueError(
                "Dense retrieval returned a document without a stable ID"
            )

        dense_results.append(
            {
                "chunk_id": str(chunk_id),
                "content": document.page_content,
                "metadata": metadata,
                "retrieval_source": "dense",
            }
        )

    # Lexical retrieval
    lexical_results = await lexical_search(
        async_engine,
        query,
        k=candidate_k,
    )

    for document in lexical_results:
        document["retrieval_source"] = "lexical"

    # Fuse ranked lists
    fused_results = reciprocal_rank_fusion(
        [dense_results, lexical_results],
        rank_constant=rank_constant,
        top_k=top_k,
    )

    return fused_results
