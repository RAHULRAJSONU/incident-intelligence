# Architecture Overview

## System Architecture

NaiveRAG follows a two-phase architecture: **Offline Indexing** and **Online Query**.

```
                       OFFLINE INDEXING (CLI / API upload / cron)
 ┌──────────┐  ┌────────┐  ┌──────────────┐  ┌────────┐  ┌──────────┐  ┌──────────┐  ┌───────────────────┐
 │ discover │→ │  load  │→ │ clean / PII  │→ │ dedup  │→ │  chunk   │→ │ (context │→ │ embed (cached)     │
 │ + skip   │  │ pdf,docx│  │ boilerplate  │  │ exact +│  │ structure│  │  header  │  │ → vectors + BM25   │
 │ unchanged│  │ html,md…│  │ normalise    │  │ near   │  │ + tokens │  │  Gemini) │  │ → registry, atomic │
 └──────────┘  └────────┘  └──────────────┘  └────────┘  └──────────┘  └──────────┘  └───────────────────┘

                       ONLINE QUERY (FastAPI, SSE streaming)
 auth → rate limit → guardrails → cache ─hit→ answer
                                    │miss
   query planning (Gemini: condense history, multi-query, HyDE)
   → hybrid retrieval, ACL pre-filtered: dense × N queries + BM25 → weighted RRF
   → relevance gate (abstain, no LLM call) → rerank → MMR → neighbour expansion → token budget
   → Gemini over numbered documents (inline [n] citations), streamed
   → citation mapping → PII scrub → cache + audit log + metrics → feedback loop
```

## Key Components

### 1. Offline Indexing Pipeline

The ingestion pipeline processes documents through sequential stages:

1. **Discovery**: Scan directories for supported file types
2. **Load**: Parse documents into structured sections (PDF, DOCX, HTML, Markdown, etc.)
3. **Clean**: Normalize text, remove boilerplate, strip repeated headers/footers
4. **PII Redaction**: Optionally redact sensitive data (emails, phones, SSNs, etc.)
5. **Deduplication**: 
   - Exact duplicates (content hash)
   - Near-duplicates (shingle Jaccard similarity)
6. **Chunking**: Split documents into token-bounded chunks with structure awareness
7. **Contextualization**: (Optional) LLM adds context headers to chunks
8. **Embedding**: Generate vector representations with persistent caching
9. **Indexing**: Store vectors and BM25 indices; register in metadata store

**Properties**:
- Incremental: Skips unchanged files
- Idempotent: Deterministic IDs ensure convergence on re-runs
- Fault-isolated: One bad file doesn't stop the batch
- Parallel processing for loading/chunking

### 2. Online Query Pipeline

The query pipeline handles user questions:

1. **Authentication**: Validate API keys with SHA-256 hashing
2. **Rate Limiting**: Prevent abuse
3. **Guardrails**: Check query for injection patterns
4. **Cache**: Check response cache (tenant-specific, index-version aware)
5. **Query Planning**: 
   - Condense conversation history
   - Generate multi-query paraphrases
   - Optional HyDE (Hypothetical Document Embeddings)
6. **Hybrid Retrieval**: Combine dense and sparse search with RRF
7. **Relevance Gate**: Abstain if no relevant results
8. **Reranking**: Cross-encoder or LLM-based reranking
9. **MMR**: Maximal Marginal Relevance for diversity
10. **Context Assembly**: Expand neighbors, fit token budget
11. **Generation**: Streamed LLM response with inline citations
12. **Output Processing**: Map citations, scrub PII
13. **Cache & Log**: Store results, log for analytics

## Data Models

### Core Models

```python
# Document: Raw loaded content
Document {
    doc_id: str
    source: str                    # file path / URL
    title: str
    mime_type: str
    sections: [Section]           # page/heading sections
    content_hash: str             # for deduplication
    tenant_id: str
    acl_groups: [str]             # access control
}

# Chunk: Retrieval unit
Chunk {
    chunk_id: str
    doc_id: str
    text: str                     # shown to LLM
    embed_text: str               # embedded text (may include headers)
    ordinal: int                  # position in doc
    token_count: int
    tenant_id: str
    acl_groups: [str]
}

# Query Result
ScoredChunk {
    chunk: Chunk
    score: float                  # combined RRF score
    scores: {str: float}          # per-retriever scores
}
```

## Flow Diagrams

### Ingestion Flow

```
File System
    ↓ (discover + skip unchanged)
[SourceItem: data, filename, metadata]
    ↓ (load_bytes)
Document {sections: [Section]}
    ↓ (clean + PII redact)
Cleaned Document
    ↓ (chunk_document)
Chunks [{chunk_id, text, embed_text, ...}]
    ↓ (embed_documents)
Embedded Chunks [{chunk_id, embedding: vec, ...}]
    ↓ (upsert)
Vector Store + BM25 Index + Registry
```

### Query Flow

```
User Query
    ↓ (auth + rate limit)
Authenticated Request
    ↓ (guardrails)
Validated Query
    ↓ (cache lookup)
Cache Hit? → Return Cached Answer
    ↓ (plan_query)
Query Plan {variants, standalone, keywords}
    ↓ (hybrid retrieve)
ScoredChunks (dense × N + sparse → RRF)
    ↓ (filter by ACL)
Access-Controlled Results
    ↓ (rerank + MMR)
Ranked Results
    ↓ (build prompt)
Prompt with Numbered Documents
    ↓ (stream_answer)
Citations → LLM → Answer with [n] markers
    ↓ (map citations)
Answer {text, citations: [{index, chunk_id, ...}]}
    ↓ (cache + log)
Stored Answer + Audit Log
```

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Web Framework | FastAPI |
| LLM | Google Gemini (gemini-3.5-flash, gemini-embedding-001) |
| Embeddings | Sentence Transformers, Voyage AI, or Gemini |
| Vector Store | Local numpy store or Qdrant (HNSW) |
| Sparse Search | BM25 |
| Cache | TTLCache with SQLite embedding cache |
| Auth | API keys with SHA-256 hashing |
| Logging | JSON logs with request IDs |
| Metrics | Prometheus counters/histograms |

## Scalability Considerations

- **API replicas**: Stateless (except in-process cache/rate limiter)
- **Vector store**: Qdrant for multi-replica deployment
- **Indexing**: Idempotent, sharded across workers
- **Caching**: Redis extension for distributed caching
- **Registry**: PostgreSQL extension for distributed metadata

## Security Features

- Per-document tenant isolation
- ACL group-based access control
- API key hashing (SHA-256)
- Constant-time key comparison
- PII redaction in outputs
- Guardrails for prompt injection
