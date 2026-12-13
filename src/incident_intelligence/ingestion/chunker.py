
from __future__ import annotations

from uuid import UUID, uuid5
from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from incident_intelligence.config import get_settings
from incident_intelligence.models import Document as SourceDocument


CHUNKING_VERSION = 1


def create_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    Construct the configured recursive text splitter.

    Chunk size and overlap are measured in characters.
    """
    settings = get_settings()

    if settings.chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not 0 <= settings.chunk_overlap < settings.chunk_size:
        raise ValueError(
            "chunk_overlap must be >= 0 and < chunk_size"
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        add_start_index=True,
        strip_whitespace=True,
    )


CHUNK_NAMESPACE = UUID("7b9b8c42-5f6e-4b8c-9a21-5e3f0d7c6a10")


def _create_chunk_id(
    document_id: str,
    chunk_index: int,
    content: str,
) -> str:
    identity = (
        f"{CHUNKING_VERSION}:"
        f"{document_id}:"
        f"{chunk_index}:"
        f"{content}"
    )

    return str(uuid5(CHUNK_NAMESPACE, identity))


def chunk_document(
    document: SourceDocument,
) -> list[LangChainDocument]:
    """
    Split a validated source document into LangChain Documents.

    Source metadata is preserved for filtering, attribution,
    authorization and retrieval evaluation.
    """
    if not document.content.strip():
        raise ValueError(
            f"Document '{document.id}' has empty content"
        )

    splitter = create_text_splitter()

    metadata = document.model_dump(
        mode="json",
        exclude={"content"},
    )

    chunks = splitter.create_documents(
        texts=[document.content],
        metadatas=[metadata],
    )

    result: list[LangChainDocument] = []

    for chunk_index, chunk in enumerate(chunks):
        chunk_id = _create_chunk_id(
            document_id=document.id,
            chunk_index=chunk_index,
            content=chunk.page_content,
        )

        chunk.metadata.update(
            {
                "document_id": document.id,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "chunking_version": CHUNKING_VERSION,
            }
        )

        chunk.id = chunk_id

        result.append(chunk)

    return result
