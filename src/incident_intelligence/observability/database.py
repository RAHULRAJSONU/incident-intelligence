"""Small async database probe used by readiness checks."""

import psycopg


def psycopg_conninfo(sqlalchemy_url: str) -> str:
    # psycopg accepts postgresql://; SQLAlchemy's driver-qualified URL is not
    # a libpq conninfo scheme. Preserve credentials/query parameters.
    return sqlalchemy_url.replace(
        "postgresql+psycopg://", "postgresql://", 1
    )


async def check_database(sqlalchemy_url: str) -> None:
    conn = await psycopg.AsyncConnection.connect(
        conninfo=psycopg_conninfo(sqlalchemy_url),
        connect_timeout=3,
    )
    try:
        await conn.execute("SELECT 1")
    finally:
        await conn.close()
