import asyncio
import logging
import sys

from langchain_postgres import PGVectorStore

from incident_intelligence.embeddings.jina import JinaEmbeddings
from incident_intelligence.retrieval.vector_store import create_pg_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)

TABLE_NAME = "incident_chunks"
TOP_K = 5

# QUERY = (
#     "What caused a production incident and what steps were taken "
#     "to mitigate and resolve it?"
# )

QUERY = (
    "What caused HikariCP connection pool exhaustion in customer-api "
    "after deployment v4.18.2, and how was the incident mitigated?"
)


async def run_smoke_test() -> None:
    logger.info(
        "Active event loop: %s",
        type(asyncio.get_running_loop()).__name__,
    )

    embeddings = JinaEmbeddings()
    engine = create_pg_engine()

    try:
        vector_store = await PGVectorStore.create(
            engine=engine,
            table_name=TABLE_NAME,
            embedding_service=embeddings,
        )

        logger.info("Searching query: %s", QUERY)

        results = await vector_store.asimilarity_search(
            query=QUERY,
            k=TOP_K,
        )

        if not results:
            logger.warning("No matching chunks returned.")
            return

        logger.info("Retrieved %d chunks", len(results))

        for rank, document in enumerate(results, start=1):
            print(f"\n{'=' * 80}")
            print(f"RANK: {rank}")
            print(f"METADATA: {document.metadata}")
            print(f"CONTENT:\n{document.page_content[:1200]}")

    finally:
        close = getattr(embeddings, "close", None)
        if callable(close):
            close()
        await engine.close()

        logger.info("Smoke test completed.")


if __name__ == "__main__":
    asyncio.run(
        run_smoke_test(),
        loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None,
    )
