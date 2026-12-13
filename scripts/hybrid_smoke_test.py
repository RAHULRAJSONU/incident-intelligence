import asyncio
import selectors

from sqlalchemy.ext.asyncio import create_async_engine

from incident_intelligence.config import get_settings
from incident_intelligence.embeddings.jina import JinaEmbeddings
from incident_intelligence.retrieval.vector_store import (
    create_pg_engine,
    create_vector_store,
)
from incident_intelligence.retrieval.hybrid_retriever import hybrid_search


def selector_loop_factory():
    loop = asyncio.SelectorEventLoop(selectors.SelectSelector())
    asyncio.set_event_loop(loop)
    return loop


async def main():
    settings = get_settings()

    async_engine = create_async_engine(
        url=settings.database_url.get_secret_value()
    )

    pg_engine = create_pg_engine()
    embeddings = JinaEmbeddings()

    try:
        vector_store = await create_vector_store(
            pg_engine,
            embeddings,
        )

        results = await hybrid_search(
            vector_store,
            async_engine,
            "high CPU utilization after deployment",
            candidate_k=40,
            top_k=10,
        )

        print(f"Hybrid retrieved {len(results)} results\n")

        for rank, result in enumerate(results, start=1):
            print(f"Rank: {rank}")
            print(f"RRF score: {result['rrf_score']:.6f}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Content: {result['content'][:250]}")
            print("-" * 60)

    finally:
        await async_engine.dispose()


if __name__ == "__main__":
    asyncio.run(main(), loop_factory=selector_loop_factory)