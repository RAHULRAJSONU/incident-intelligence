
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.documents import Document as LangChainDocument
from langchain_postgres import PGVectorStore

from incident_intelligence.ingestion.chunker import chunk_document
from incident_intelligence.models import Document as SourceDocument


@dataclass(frozen=True, slots=True)
class IngestionResult:
    documents_processed: int
    chunks_created: int
    chunk_ids: tuple[str, ...]


def chunk_documents(
    documents: Sequence[SourceDocument],
) -> list[LangChainDocument]:
    """
    Convert validated source documents into vector-store documents.
    """
    chunks: list[LangChainDocument] = []

    for document in documents:
        chunks.extend(chunk_document(document))

    return chunks


async def persist_chunks(
    vector_store: PGVectorStore,
    chunks: Sequence[LangChainDocument],
    batch_size: int = 64,
) -> list[str]:
    """
    Persist chunks in bounded batches.

    Returns vector-store IDs for successfully persisted chunks.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    persisted_ids: list[str] = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]

        ids = await vector_store.aadd_documents(
            documents=list(batch),
            ids=[str(chunk.id) for chunk in batch],
        )

        persisted_ids.extend(ids)

    return persisted_ids


async def ingest_documents(
    documents: Sequence[SourceDocument],
    vector_store: PGVectorStore,
    batch_size: int = 64,
) -> IngestionResult:
    """
    Chunk and persist source documents using the configured
    PGVectorStore embedding service.
    """
    if not documents:
        return IngestionResult(
            documents_processed=0,
            chunks_created=0,
            chunk_ids=(),
        )

    chunks = chunk_documents(documents)

    ids = await persist_chunks(
        vector_store=vector_store,
        chunks=chunks,
        batch_size=batch_size,
    )

    return IngestionResult(
        documents_processed=len(documents),
        chunks_created=len(chunks),
        chunk_ids=tuple(ids),
    )
