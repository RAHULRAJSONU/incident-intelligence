"""Factories for the PostgreSQL/pgvector persistence layer."""

from langchain_postgres import PGEngine, PGVectorStore
from sqlalchemy.ext.asyncio import create_async_engine

from incident_intelligence.config import get_settings
from incident_intelligence.embeddings.jina import JinaEmbeddings


def create_pg_engine() -> PGEngine:
    """Create the application's single PGEngine instance."""
    settings = get_settings()
    async_engine = create_async_engine(
        url=settings.database_url.get_secret_value()
    )
    # Bind without a background loop so async operations run on the caller's loop
    # (required on Windows where asyncio.run uses loop_factory=SelectorEventLoop).
    return PGEngine.from_engine(async_engine)


async def create_vector_store(
    engine: PGEngine, embeddings: JinaEmbeddings
) -> PGVectorStore:
    """Bind a vector store to an already provisioned table.

    This deliberately does not create or mutate schema during app startup.
    """
    settings = get_settings()
    return await PGVectorStore.create(
        engine=engine,
        table_name=settings.vector_table_name,
        embedding_service=embeddings,
    )
