
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from langchain_postgres import PGEngine, PGVectorStore

from incident_intelligence.api.routes.chat import router as chat_router
from incident_intelligence.api.routes.health import router as health_router
from incident_intelligence.config import get_settings
from incident_intelligence.embeddings.jina import JinaEmbeddings
from incident_intelligence.retrieval.vector_store import (
    create_pg_engine, create_vector_store,
)

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Own shared clients for exactly the lifetime of this application process."""
    engine: PGEngine | None = None
    embeddings: JinaEmbeddings | None = None
    try:
        engine = create_pg_engine()
        embeddings = JinaEmbeddings()
        vector_store: PGVectorStore = await create_vector_store(engine, embeddings)

        # Publish resources only after all startup initialization succeeds.
        app.state.pg_engine = engine
        app.state.embeddings = embeddings
        app.state.vector_store = vector_store
        app.state.resources_initialized = True
        yield
    finally:
        app.state.resources_initialized = False
        if embeddings is not None:
            embeddings.close()
        if engine is not None:
            await engine.close()


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    application.include_router(health_router)
    application.include_router(chat_router)
    return application


app = create_app()