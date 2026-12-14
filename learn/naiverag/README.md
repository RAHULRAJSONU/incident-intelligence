# NaiveRAG Learning Path (External Reference + Runnable Python Labs)

> [!NOTE]
> **Curriculum Scope Note:** The theoretical Markdown guides under `modules/` document an external **NaiveRAG** architecture built around Gemini (`google-generativeai`) and e-commerce sample docs (`rag.cli`).
> For the **Incident Intelligence** repository stack (Groq + pgvector + offline `--mock`), see [learn/README.md](file:///C:/ws/incident-intelligence/learn/README.md) and the self-contained Python labs in [practical/](file:///C:/ws/incident-intelligence/learn/naiverag/practical/README.md).

A comprehensive guide to understanding and implementing the NaiveRAG production-grade RAG system.

## Overview

NaiveRAG is a production-ready Retrieval-Augmented Generation system featuring hybrid retrieval (vector + keyword search), document indexing, access control, and source citation.

## Learning Modules

### 1. Architecture & Concepts
- [Architecture Overview](./modules/01-architecture.md)
- [Offline vs Online Pipeline](./modules/01-architecture.md#offline-vs-online-pipeline)
- [Key Components](./modules/01-architecture.md#key-components)

### 2. Data Ingestion Pipeline
- [Document Loading](./modules/02-ingestion/01-loaders.md)
- [Text Cleaning & PII Redaction](./modules/02-ingestion/02-cleaning.md) ← **+ Practical Lab**
- [Deduplication](./modules/02-ingestion/03-dedup.md) ← **+ Practical Lab**
- [Chunking Strategies](./modules/02-ingestion/04-chunking.md) ← **+ Practical Lab**
- [Embedding & Indexing](./modules/02-ingestion/05-embedding.md) ← **+ Practical Lab**

### 3. Hybrid Retrieval
- [Dense vs Sparse Search](./modules/03-retrieval/01-dense-sparse.md) ← **+ Practical Lab**
- [Query Transformations](./modules/03-retrieval/02-query-transform.md)
- [Reciprocal Rank Fusion (RRF)](./modules/03-retrieval/03-rrf.md) ← **+ Practical Lab**
- [MMR Diversification](./modules/03-retrieval/04-mmr.md) ← **+ Practical Lab**
- [Relevance Gate & Abstention](./modules/03-retrieval/05-abstention.md) ← **+ Practical Lab**

### 4. Generation & Response
- [Gemini Integration](./modules/04-generation/01-gemini.md) ← **+ Practical Lab**
- [Citation Mapping](./modules/04-generation/02-citations.md)
- [Streaming Responses](./modules/04-generation/03-streaming.md)

### 5. Production Features
- [Access Control & ACL](./modules/05-production/01-access-control.md) ← **+ Practical Lab**
- [Caching Strategy](./modules/05-production/02-caching.md) ← **+ Practical Lab**
- [Guardrails & Security](./modules/05-production/03-guardrails.md) ← **+ Practical Lab**
- [Observability](./modules/05-production/04-observability.md) ← **+ Practical Lab**

### 6. Implementation Deep Dives
- [Code Structure](./modules/06-implementation/01-code-structure.md) ← **+ Practical Lab**
- [Configuration](./modules/06-implementation/02-configuration.md) ← **+ Practical Lab**
- [API Design](./modules/06-implementation/03-api-design.md) ← **+ Practical Lab**

## Quick Start

1. Read [Architecture Overview](./modules/01-architecture.md) for system understanding
2. Explore [Ingestion Pipeline](./modules/02-ingestion/) for offline processing
3. Study [Hybrid Retrieval](./modules/03-retrieval/) for query processing
4. Review [Production Features](./modules/05-production/) for deployment

## 🧪 Practical Labs

For hands-on learning, see the **[practical/](./practical/)** folder:

| Lab | Topic | Time |
|-----|-------|------|
| 0 | Mini RAG in 10 min | 15 min |
| 1 | Document Loaders | 30 min |
| 2 | Cleaning & PII | 25 min |
| 3 | Chunking | 30 min |
| 4 | Embeddings & Retrieval | 45 min |
| 5 | Hybrid Retrieval (RRF, MMR) | 30 min |
| 6 | LLM Generation & Citations | 30 min |
| 7 | Production Features (ACL, caching, guardrails) | 30 min |

**Each lab includes**:
- Mini-projects to implement key features
- Exercises with no answers (figure it out!)
- Debugging tips and common pitfalls
- Bonus challenges for deeper learning

## Key Concepts

| Concept | Description |
|---------|-------------|
| Hybrid Retrieval | Combines dense (vector) and sparse (BM25) search for improved recall |
| RRF | Reciprocal Rank Fusion merges results from multiple retrievers |
| Abstention | System refrains from answering when no relevant context is found |
| ACL | Access Control Lists for document-level security |
| Incremental Indexing | Skips unchanged files during re-indexing |
| Contextual Chunking | Adds LLM-written context headers to embedded chunks |

## Prerequisites

- Python 3.9+
- Basic understanding of LLMs and RAG concepts
- Familiarity with FastAPI and async programming helpful

## Next Steps

1. **Start with Theory**: Read `modules/01-architecture.md`
2. **Do Hands-on Labs**: Try labs in `practical/` folder
3. **Build a Project**: Pick from `practical/PROJECTS.md`
4. **Deploy to Production**: Use `practical/08-production-lab.md`

## 📚 Learning Path Recommendations

### For Beginners (0–2 weeks)
1. Read `01-architecture.md`
2. Complete labs 0–3
3. Build **Project 0: CLI RAG**

### For Intermediate (2–4 weeks)
1. Read `02-ingestion/` and `03-retrieval/`
2. Complete labs 4–6
3. Build **Project 1: Web Demo**

### For Advanced (4+ weeks)
1. Read `05-production/` and `06-implementation/`
2. Complete labs 7–8
3. Build **Project 2–4** (choose one)

## Feedback?

Found an issue or have a suggestion?  
Open an issue or submit a PR in the main repository.
