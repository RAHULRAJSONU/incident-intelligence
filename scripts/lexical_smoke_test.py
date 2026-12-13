import asyncio
import selectors

from incident_intelligence.retrieval.lexical_store import lexical_search
from sqlalchemy.ext.asyncio import create_async_engine

from incident_intelligence.config import get_settings


def selector_loop_factory():
    loop = asyncio.SelectorEventLoop(selectors.SelectSelector())
    asyncio.set_event_loop(loop)
    return loop


async def main():
    settings = get_settings()

    async_engine = create_async_engine(
        url=settings.database_url.get_secret_value()
    )

    try:
        results = await lexical_search(
            async_engine,
            "high CPU utilization after deployment",
            k=10,
        )

        print(f"Retrieved {len(results)} results\n")

        for index, result in enumerate(results, start=1):
            print(f"Rank: {index}")
            print(f"Score: {result['score']}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Content: {result['content'][:200]}")
            print("-" * 60)

    finally:
        await async_engine.dispose()


if __name__ == "__main__":
    asyncio.run(main(), loop_factory=selector_loop_factory)