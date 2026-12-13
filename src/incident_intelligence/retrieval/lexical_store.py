"""PostgreSQL full-text lexical retrieval."""

import re
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from incident_intelligence.config import get_settings


async def lexical_search(
    async_engine: AsyncEngine,
    query: str,
    k: int = 10,
) -> list[dict[str, Any]]:
    """Retrieve chunks using PostgreSQL full-text relevance ranking."""

    if not query.strip():
        return []

    if k <= 0:
        raise ValueError("k must be greater than zero")

    settings = get_settings()
    table_name = settings.vector_table_name

    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", table_name):
        raise ValueError(f"Invalid table name: {table_name}")

    sql = text(
        f"""
        WITH parsed_query AS (
            SELECT regexp_replace(
                plainto_tsquery('english', :query)::text,
                '&',
                '|',
                'g'
            )::tsquery AS tsq
        )
        SELECT
            langchain_id::text AS chunk_id,
            content,
            langchain_metadata AS metadata,
            ts_rank_cd(
                to_tsvector('english', content),
                parsed_query.tsq
            ) AS score
        FROM {table_name}
        CROSS JOIN parsed_query
        WHERE to_tsvector('english', content)
              @@ parsed_query.tsq
        ORDER BY score DESC
        LIMIT :k
        """
    )

    async with async_engine.connect() as connection:
        result = await connection.execute(
            sql,
            {"query": query, "k": k},
        )

        return [dict(row) for row in result.mappings().all()]