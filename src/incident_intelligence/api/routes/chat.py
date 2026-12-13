"""
Chat endpoint — agentic RAG chatbot with multi-turn memory.

INTERVIEW NOTES:
  - Stateless endpoint: conversation history travels in the request body
    (short-term memory). The vector store provides long-term semantic memory.
  - LCEL chain: query_rewrite | retrieve | format_context | generate | parse
  - Structured ChatResponse with source citations prevents free-form hallucination.
  - access_groups filtering enforces RBAC before chunks reach the LLM.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_postgres import PGEngine, PGVectorStore
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncEngine

from incident_intelligence.dependencies import get_pg_engine, get_vector_store
from incident_intelligence.generation.chain import create_chat_model
from incident_intelligence.generation.prompts import (
    CONVERSATIONAL_RAG_PROMPT,
    QUERY_REWRITE_PROMPT,
)
from incident_intelligence.retrieval.hybrid_retriever import hybrid_search

router = APIRouter(prefix="/chat", tags=["chat"])


# ---------------------------------------------------------------------------
# REQUEST / RESPONSE MODELS  (Pydantic = structured I/O, validated automatically)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str = Field(pattern="^(human|ai)$")
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Short-term memory: caller sends the conversation history each turn.
    # Cap at 10 turns to stay within the context window budget.
    history: list[ChatMessage] = Field(default_factory=list, max_length=10)
    # RBAC: caller declares their groups; we filter chunks accordingly.
    access_groups: list[str] = Field(default_factory=lambda: ["public"])


class SourceChunk(BaseModel):
    chunk_id: str
    document_id: str | None = None
    document_title: str | None = None
    document_type: str | None = None
    retrieval_source: str  # "dense" | "lexical"
    rrf_score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    rewritten_query: str | None = None


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _filter_by_access(
    chunks: list[dict],
    caller_groups: list[str],
) -> list[dict]:
    """Remove chunks the caller is not authorised to see (RBAC)."""
    caller_set = set(caller_groups)
    result = []
    for chunk in chunks:
        groups = set(chunk.get("metadata", {}).get("access_groups", ["public"]))
        if caller_set.intersection(groups):
            result.append(chunk)
    return result


def _format_context(chunks: list[dict]) -> str:
    """Render retrieved chunks as numbered context blocks for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        header = f"[{i}] {meta.get('title', 'Unknown')} ({meta.get('document_type', '')})"
        parts.append(f"{header}\n{chunk['content']}")
    return "\n\n---\n\n".join(parts)


def _build_chat_history(messages: list[ChatMessage]) -> list[tuple[str, str]]:
    """Convert ChatMessage list to LangChain (role, content) tuple pairs."""
    return [(m.role, m.content) for m in messages]


# ---------------------------------------------------------------------------
# ENDPOINT
# ---------------------------------------------------------------------------

@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    vector_store: Annotated[PGVectorStore, Depends(get_vector_store)],
    pg_engine: Annotated[PGEngine, Depends(get_pg_engine)],
) -> ChatResponse:
    """
    Agentic RAG chat endpoint.

    Flow:
      1. Rewrite user question for better retrieval (prompt engineering).
      2. Hybrid search: dense (pgvector) + lexical (PostgreSQL FTS) + RRF fusion.
      3. RBAC filter: drop chunks the caller cannot see.
      4. Build context string from surviving chunks.
      5. Generate grounded answer via LCEL chain.
    """
    llm = create_chat_model()

    # --- Step 1: Query rewriting (improves retrieval recall) ----------------
    rewrite_chain = QUERY_REWRITE_PROMPT | llm | StrOutputParser()
    rewritten: str = await rewrite_chain.ainvoke({"question": request.question})

    # --- Step 2: Hybrid retrieval -------------------------------------------
    async_engine: AsyncEngine = pg_engine._engine  # type: ignore[attr-defined]
    raw_chunks = await hybrid_search(
        vector_store=vector_store,
        async_engine=async_engine,
        query=rewritten,
        top_k=5,
    )

    # --- Step 3: RBAC filter ------------------------------------------------
    authorised_chunks = _filter_by_access(raw_chunks, request.access_groups)

    if not authorised_chunks:
        return ChatResponse(
            answer="I don't have accessible information to answer that question.",
            sources=[],
            rewritten_query=rewritten,
        )

    # --- Step 4: Format context ---------------------------------------------
    context = _format_context(authorised_chunks)

    # --- Step 5: Generate via LCEL chain ------------------------------------
    generation_chain = CONVERSATIONAL_RAG_PROMPT | llm | StrOutputParser()
    answer: str = await generation_chain.ainvoke(
        {
            "context": context,
            "question": request.question,
            "chat_history": _build_chat_history(request.history),
        }
    )

    # --- Step 6: Build structured response with citations -------------------
    sources = [
        SourceChunk(
            chunk_id=chunk["chunk_id"],
            document_id=chunk.get("metadata", {}).get("document_id"),
            document_title=chunk.get("metadata", {}).get("title"),
            document_type=chunk.get("metadata", {}).get("document_type"),
            retrieval_source=chunk.get("retrieval_source", "unknown"),
            rrf_score=chunk.get("rrf_score", 0.0),
        )
        for chunk in authorised_chunks
    ]

    return ChatResponse(
        answer=answer,
        sources=sources,
        rewritten_query=rewritten,
    )
