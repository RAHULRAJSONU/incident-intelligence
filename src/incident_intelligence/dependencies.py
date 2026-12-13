"""FastAPI dependencies for lifespan-owned shared resources."""

from fastapi import Request
from langchain_postgres import PGEngine, PGVectorStore

from incident_intelligence.embeddings.jina import JinaEmbeddings


def get_pg_engine(request: Request) -> PGEngine:
    engine = getattr(request.app.state, "pg_engine", None)
    if engine is None:
        raise RuntimeError("PGEngine is not initialized")
    return engine


def get_embeddings(request: Request) -> JinaEmbeddings:
    embeddings = getattr(request.app.state, "embeddings", None)
    if embeddings is None:
        raise RuntimeError("Embedding client is not initialized")
    return embeddings


def get_vector_store(request: Request) -> PGVectorStore:
    vector_store = getattr(request.app.state, "vector_store", None)
    if vector_store is None:
        raise RuntimeError("Vector store is not initialized")
    return vector_store
