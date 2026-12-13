
from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document as LangChainDocument

from incident_intelligence.ingestion.pipeline import persist_chunks


@pytest.mark.asyncio
async def test_persist_chunks_batches_documents():
    vector_store = AsyncMock()

    vector_store.aadd_documents.side_effect = [
        ["id-1", "id-2"],
        ["id-3"],
    ]

    chunks = [
        LangChainDocument(page_content=f"chunk-{i}", id=f"id-{i}")
        for i in range(3)
    ]

    ids = await persist_chunks(
        vector_store=vector_store,
        chunks=chunks,
        batch_size=2,
    )

    assert ids == ["id-1", "id-2", "id-3"]
    assert vector_store.aadd_documents.await_count == 2
