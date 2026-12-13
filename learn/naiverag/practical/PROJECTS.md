# Projects: Build Your Own Mini RAG

> **Goal**: Apply what you learned in labs. Pick one project, build it, and ship it.

---

## Project 0: CLI RAG (Beginner)

Build a command-line RAG system that:
- Loads documents from a folder
- Chunks and embeds them
- Answers questions with citations

**Features**:
```bash
# Index documents
python rag.py ingest ./docs

# Query
python rag.py query "What is your refund policy?"

# Stream answer
python rag.py query --stream "How do I contact support?"
```

**Skills used**: Loaders, chunking, embeddings, generation.

**Time**: 2–4 hours

---

## Project 1: Web Demo (Beginner+)

Build a FastAPI web app that:
- Uploads documents
- Searches and answers
- Streams responses

**API**:
```http
POST /v1/documents
  - file: PDF/MD/TXT

POST /v1/query
  - query: string
  - stream?: boolean
```

**UI**: Simple HTML form + SSE client.

**Time**: 4–6 hours

---

## Project 2: Hybrid Search Playground (Intermediate)

A notebook/web app to:
- Compare dense vs sparse vs hybrid retrieval
- Tune RRF/RRF weights
- Visualize MMR diversity

**Features**:
- Sliders: λ for MMR, k for RRF
- Toggle: enable/disable multi-query
- Charts: precision/recall curves

**Time**: 3–5 hours

---

## Project 3: Multi-Tenant SaaS RAG (Advanced)

A production-ready system with:
- Tenant isolation (ACL per user)
- Per-tenant caching
- Rate limiting & billing metrics

**Features**:
- API keys with SHA-256 hashing
- Redis caching
- Prometheus metrics

**Time**: 8–12 hours

---

## Project 4: Custom Embeddings Pipeline (Advanced)

Build a full pipeline:
- Use Voyage AI or Gemini embeddings
- Add caching with SQLite
- Parallel processing

**Features**:
- Provider selection in `.env`
- Embedding cache with TTL
- Batch embedding + upsert

**Time**: 4–8 hours

---

## Getting Started

1. Pick a project
2. Read relevant modules in `../modules/`
3. Run labs 1–7 to understand pieces
4. Build in `learn/naiverag/projects/your-project/`
5. Share your code & learnings!

---

## Template: Project Folder

```bash
mkdir -p learn/naiverag/projects/my-rag
touch learn/naiverag/projects/my-rag/main.py
touch learn/naiverag/projects/my-rag/requirements.txt
```

**requirements.txt** (example):
```
sentence-transformers
google-generativeai
fastapi
uvicorn
```

---

## Tips

- Start small: one loader, one query path.
- Test each module independently.
- Add logging early (`print()` is fine).
- Use Git: commit after each feature.
- Share your code with peers for feedback.

---

## Next Steps

1. Review `../README.md` for module map
2. Pick a project → start coding
3. Use `../cheatsheet.md` for CLI/API reference
4. Ask questions → fix bugs → ship it!