"""One-time local schema provisioning; not run by FastAPI startup."""

import asyncio
import sys

import psycopg

from incident_intelligence.config import get_settings
from incident_intelligence.observability.database import psycopg_conninfo
from incident_intelligence.retrieval.vector_store import create_pg_engine


async def main_async() -> None:
    settings = get_settings()
    conninfo = psycopg_conninfo(settings.database_url.get_secret_value())
    async with await psycopg.AsyncConnection.connect(conninfo=conninfo) as conn:
        cursor = await conn.execute(
            "SELECT to_regclass(%s) IS NOT NULL",
            (f"public.{settings.vector_table_name}",),
        )
        row = await cursor.fetchone()
        exists = bool(row and row[0])

    if exists:
        print(f"Table public.{settings.vector_table_name} already exists; leaving it unchanged.")
        print("Validate its vector dimension and columns before using it.")
        return

    engine = create_pg_engine()
    try:
        await engine.ainit_vectorstore_table(
            table_name=settings.vector_table_name,
            vector_size=settings.embedding_dimension,
        )
        print(f"Created public.{settings.vector_table_name}.")
    finally:
        await engine.close()


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
