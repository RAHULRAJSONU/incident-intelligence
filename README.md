# Incident Intelligence

A production-grade RAG-based incident intelligence system for SRE teams. Answers questions about incidents, postmortems, and runbooks using hybrid retrieval (dense + lexical) with structured outputs and full observability.

## Tech Stack

- **LLM**: Groq (Qwen3/Claude/Llama) with LangChain
- **Embeddings**: Jina (1024-dim) + local sentence-transformers fallback
- **Vector Store**: PostgreSQL + pgvector
- **Web Framework**: FastAPI with lifespan-managed async resources
- **Type Safety**: Pydantic v2 BaseModel everywhere
- **Observability**: LangSmith tracing, structured logging, health probes

## Architecture

```
User Query → Query Rewrite → Hybrid Retrieval (Dense + Lexical)
                          ↓
        Reciprocal Rank Fusion → Context Assembly → LLM → Structured Answer
```

## Quick Start

1. Copy `.env.example` to `.env` and fill in your API keys
2. Run `python -m scripts.setup_db` to initialize PostgreSQL
3. Run `python -m scripts.ingest_data` to index documents
4. Run `uvicorn src.incident_intelligence.main:app --reload`
5. Open `http://localhost:8000/docs` for API documentation

## Project Structure

```
src/incident_intelligence/
├── api/               # FastAPI routes (health, chat)
├── embeddings/        # Jina + local embedding providers
├── ingestion/         # Document loading, chunking, persistence
├── retrieval/         # Hybrid search, RRF, vector + lexical stores
├── generation/        # Prompts, chain, LLM orchestration
├── intent/            # Intent classification & routing
├── models.py          # Pydantic data models
├── config.py          # Settings, environment variables
└── main.py            # FastAPI app factory
```

## Key Concepts for Interview

### Hybrid Retrieval
- **Dense**: Semantic search via embeddings (Jina embeddings-v3)
- **Lexical**: PostgreSQL FTS for exact term matches (error codes, stack traces)
- **RRF**: Reciprocal Rank Fusion combines both with no hyperparameters

### Structured Outputs
- Pydantic models enforce schema validation
- LLM must return valid JSON matching the schema
- Prevents hallucinated fields and free-text answers

### RAG Safety
- `temperature=0` for deterministic answers
- Access group filtering for RBAC
- Context window sizing: 800 chars/chunk, 5 chunks max
- System prompt hard-coded with "answer only from retrieved context"

### Production Patterns
- Lifespan manager owns DB connections and embeddings client
- Async resource cleanup on shutdown
- Health probes: `/live` (process alive) vs `/ready` (DB + deps available)
- No secrets in logs (Pydantic SecretStr, format strings with `*`)

## Environment Variables

```bash
DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/incident_rag
JINA_ENDPOINT=https://api.jina.ai/v1/embeddings
JINA_API_KEY=sk_...
JINA_EMBEDDING_MODEL=jina-embeddings-v3
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile
VECTOR_TABLE_NAME=incident_chunks
CHUNK_SIZE=800
CHUNK_OVERLAP=120
RETRIEVAL_TOP_K=5
```

## Evaluation Metrics

| Metric | Tool | Goal |
|--------|------|------|
| Faithfulness | RAGAS | Answer supported by retrieved context |
| Context Precision | RAGAS | Retrieved chunks are relevant |
| Answer Relevance | RAGAS | Answer addresses the question |
| Latency | LangSmith | P95 < 2s for RAG pipeline |

## Related Resources

- `INTERVIEW_PREP.md` — 18 production scenarios with code references
- `src/incident_intelligence/data/raw/` — Sample incident postmortems and runbooks
- `learn/` — Standalone Python modules demonstrating each concept
