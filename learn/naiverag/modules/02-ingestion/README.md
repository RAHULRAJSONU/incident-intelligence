# Ingestion Pipeline Modules

This folder contains detailed guides for each stage of the NaiveRAG ingestion pipeline.

## Modules

### 01 - Loaders
- Document loading for PDF, DOCX, HTML, Markdown, JSON, CSV
- Registration pattern for custom formats
- Structure preservation (pages, headings, tables)

### 02 - Cleaning
- Unicode normalization (NFKC)
- Control character removal
- De-hyphenation
- PII redaction (email, phone, SSN, etc.)
- Production alternatives (Presidio, Comprehend, DLP)

### 03 - Deduplication
- Exact deduplication (content hash)
- Near-duplicate detection (shingle Jaccard)
- Configuration thresholds
- Performance optimization

### 04 - Chunking
- Recursive strategy (paragraph → line → sentence → word)
- Markdown strategy (structure-aware)
- Sentence strategy (whole sentences only)
- Overlap handling
- Token counting and budgeting

### 05 - Embedding
- Hash embedder (dev/test)
- Sentence Transformers (production)
- Voyage AI (commercial)
- Gemini embeddings (commercial)
- Persistent caching
- Vector storage (local/Qdrant)

## Learning Path

1. Start with **Loaders** to understand document parsing
2. Learn **Cleaning** for text normalization
3. Study **Deduplication** for efficient indexing
4. Master **Chunking** for optimal retrieval
5. Understand **Embedding** for semantic search

## Key Concepts

| Concept | Purpose |
|---------|---------|
| Section | Logical piece of a document (page, heading, table) |
| Chunk | Unit of retrieval (token-bounded) |
| Content Hash | Deterministic ID for deduplication |
| Shingle | Contiguous token subsequence for similarity |
| Embedding | Vector representation of text |

## Best Practices

- **Chunk size**: 512 tokens for general text, 256 for code
- **Overlap**: 10-20% of chunk size
- **Embedding provider**: Hash for dev, Sentence Transformers for production
- **Dedup threshold**: 0.95 for most documents
