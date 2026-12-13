# NaiveRAG Cheatsheet

## Quick Reference

### Installation

```bash
# Install
pip install -e ".[dev]"

# Create .env file
cp .env.example .env
# Add GEMINI_API_KEY=your_key

# Index documents
python -m rag.cli ingest data/sample_docs --groups public

# Query from CLI
python -m rag.cli query "What is the refund policy?"

# Start server
python -m rag.cli serve
```

### Key Commands

```bash
# Index a directory
python -m rag.cli ingest data/docs --groups public

# Query
python -m rag.cli query "How do I reset my password?"

# Search (no LLM)
python -m rag.cli search "E-4012"

# Evaluate
python -m rag.cli eval data/eval/golden.jsonl

# Generate API key
python -m rag.cli keygen --key-id me --groups public --role writer

# Serve
python -m rag.cli serve
```

### Configuration

```bash
# Environment variables
RAG_GEMINI_API_KEY=your_key
RAG_GEMINI_MODEL=gemini-3.5-flash
RAG_EMBEDDING_PROVIDER=gemini
RAG_CHUNK_SIZE=512
RAG_MULTI_QUERY=3
RAG_REDACT_PII=true
```

### API Requests

```bash
# Query
curl -s localhost:8000/v1/query \
  -H "x-api-key: rag_..." \
  -d '{"query":"What is the refund policy?"}'

# Stream query
curl -N localhost:8000/v1/query \
  -H "x-api-key: rag_..." \
  -d '{"query":"and for taxis?","stream":true}'

# Upload document
curl -s localhost:8000/v1/documents \
  -H "x-api-key: rag_..." \
  -F files=@policy.pdf \
  -F acl_groups=hr

# Feedback
curl -s localhost:8000/v1/feedback \
  -H "x-api-key: rag_..." \
  -d '{"request_id":"...","rating":1}'
```

## Architecture

### Ingestion Pipeline

```
Discover → Load → Clean/PII → Dedup → Chunk → Contextualize → Embed → Index
```

### Query Pipeline

```
Auth → Guardrails → Cache → Query Planning → Hybrid Retrieval → 
Rerank → MMR → Abstain → Generation → Citations → Cache
```

## Core Concepts

| Concept | Purpose |
|---------|---------|
| **Hybrid Retrieval** | Dense (vector) + Sparse (BM25) search |
| **RRF** | Reciprocal Rank Fusion for merging results |
| **MMR** | Maximal Marginal Relevance for diversity |
| **Abstention** | Refrain from answering when no relevant context |
| **ACL** | Access Control Lists for document security |
| **Caching** | Response and embedding caching |

## Configuration Reference

### LLM Settings

| Variable | Default | Notes |
|----------|---------|-------|
| `GEMINI_API_KEY` | - | Required for LLM |
| `RAG_GEMINI_MODEL` | gemini-3.5-flash | Any Gemini model |
| `RAG_LLM_EFFORT` | medium | Generation effort |

### Embedding Settings

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_EMBEDDING_PROVIDER` | sentence_transformers | hash/sentence_transformers/voyage/gemini |
| `RAG_EMBEDDING_MODEL` | BAAI/bge-small-en-v1.5 | Model name |
| `RAG_EMBEDDING_DIM` | 384 | Vector dimension |

### Ingestion Settings

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_CHUNK_STRATEGY` | recursive | recursive/markdown/sentence |
| `RAG_CHUNK_SIZE` | 512 | Token chunk size |
| `RAG_CHUNK_OVERLAP` | 64 | Token overlap |
| `RAG_REDACT_PII` | false | Enable PII redaction |

### Retrieval Settings

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_RETRIEVAL_MODE` | hybrid | dense/sparse/hybrid |
| `RAG_MULTI_QUERY` | 3 | Query variants |
| `RAG_HYDE` | false | Enable HyDE |
| `RAG_MMR_LAMBDA` | 0.7 | Diversity tradeoff |
| `RAG_ABSTAIN_MIN_DENSE` | 0.2 | Dense threshold |
| `RAG_ABSTAIN_MIN_SPARSE` | 8.0 | Sparse threshold |

## File Structure

```
rag/
├── config.py          # Settings
├── models.py          # Domain models
├── embeddings.py      # Embedding providers
├── index.py           # Index management
├── service.py         # Online query service
├── ingestion/         # Offline pipeline
├── stores/            # Vector/BM25 stores
├── retrieval/         # Query pipeline
├── generation/        # LLM integration
├── api/               # FastAPI endpoints
└── tests/             # Test suite
```

## Common Tasks

### Change Chunk Size

```python
# In .env
RAG_CHUNK_SIZE=256
RAG_CHUNK_OVERLAP=32

# Re-index
python -m rag.cli ingest data/docs --rebuild
```

### Use Different Embedding Model

```python
# In .env
RAG_EMBEDDING_PROVIDER=sentence_transformers
RAG_EMBEDDING_MODEL=BAAI/bge-base-en-v1.5

# Re-index
python -m rag.cli ingest data/docs --rebuild
```

### Enable PII Redaction

```python
# In .env
RAG_REDACT_PII=true
```

### Add API Key

```bash
# Generate key
python -m rag.cli keygen --key-id user@example.com --groups engineering --role reader
```

## Performance Tuning

### Reduce Latency

```bash
RAG_MULTI_QUERY=0
RAG_HYDE=false
RAG_RERANKER=none
RAG_FINAL_TOP_K=4
```

### Improve Recall

```bash
RAG_MULTI_QUERY=5
RAG_DENSE_TOP_K=60
RAG_SPARSE_TOP_K=60
RAG_FINAL_TOP_K=16
```

### Reduce Costs

```bash
RAG_CACHE_TTL_S=7200
RAG_MULTI_QUERY=1
RAG_HYDE=false
RAG_LLM_EFFORT=low
```

## Troubleshooting

### Issue: Empty Results

**Solutions**:
1. Check embedding provider is configured
2. Verify documents were indexed
3. Increase `RAG_FINAL_TOP_K`
4. Enable `RAG_MULTI_QUERY`

### Issue: Slow Responses

**Solutions**:
1. Disable multi-query
2. Disable reranking
3. Increase cache TTL
4. Use local vector store

### Issue: PII Not Redacted

**Solutions**:
1. Set `RAG_REDACT_PII=true`
2. Re-index documents

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/query` | POST | Query RAG system |
| `/v1/search` | POST | Retrieve documents |
| `/v1/documents` | GET | List documents |
| `/v1/documents` | POST | Upload documents |
| `/v1/documents/{id}` | DELETE | Delete document |
| `/v1/feedback` | POST | Submit feedback |
| `/healthz` | GET | Liveness probe |
| `/readyz` | GET | Readiness probe |

## Debugging

### Enable Debug Logging

```bash
RAG_LOG_LEVEL=DEBUG
```

### Check Cache

```python
# Check if query is cached
key = cache_key(tenant, groups, query, filters, index_version)
cached = cache.get(key)
```

### Monitor Metrics

```bash
# Prometheus metrics
curl http://localhost:8000/metrics
```