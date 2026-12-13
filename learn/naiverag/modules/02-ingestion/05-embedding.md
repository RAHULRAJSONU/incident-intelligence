# Embedding & Indexing

## Overview

Embedding converts text into vectors for semantic search. NaiveRAG supports multiple embedding providers and uses caching for efficiency.

## 🧪 Practical Lab: Embeddings & Indexing

### Mini-Project: Build a Tiny Embedder

**Goal**: Create a hash-based embedder (no dependencies) to understand how embeddings work.

**Steps**:

1. Tokenize text into words + character trigrams
2. Hash features to fixed dimension (e.g., 384)
3. Assign +1/-1 values based on hash bits
4. L2-normalize

**Test**: Same text → same vector (deterministic).

**Bonus**: Compare with Sentence Transformers model.

---

### Exercise 1: Embedder Comparison

**Try**: Embed these with three methods:

| Text | Hash | Sentence Transformers | Gemini |
|------|------|-----------------------|--------|
| "cat sat on mat" | ? | ? | ? |
| "feline rested on rug" | ? | ? | ? |

**Question**: Which method detects semantic similarity? Which only matches keywords?

---

### Exercise 2: Query Prefix Effect

**Goal**: Understand why Sentence Transformers use a prefix for queries.

**Try**: Embed these with and without prefix:

```python
prefix = "Represent this sentence for searching relevant passages: "

# With prefix
q1 = embed(prefix + "What is your refund policy?")

# Without prefix  
q2 = embed("What is your refund policy?")
```

**Check**: Cosine similarity between `q1` and doc embeddings vs `q2`.

---

### Exercise 3: Cache Warm-Up

**Goal**: Pre-embed known documents to speed up first search.

**Try**: Write a script that:
1. Loads 100 documents
2. Checks cache for each embedding
3. Embeds missing ones
4. Saves to cache

**Measure**: Time for first vs second search.

---

### Debugging Tips

- **Dimension mismatch**: Check `model.get_sentence_embedding_dimension()` matches config
- **Normalization**: Always normalize before cosine similarity
- **Batch size**: Start with 64, increase if GPU memory allows

---

## When Embedding Fails (Common Issues)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Same vector for all docs | Wrong model or tokenization | Check tokenizer config |
| Very sparse vectors | Hash collisions | Increase dimension (e.g., 768) |
| Slow embeddings | Small batch size | Increase `batch_size` to 256+ |
| High memory use | Large model | Try `all-MiniLM-L6-v2` instead of `all-mpnet` |

---

## Configuration Tips

```bash
# Development (fast, low quality)
RAG_EMBEDDING_PROVIDER=hash
RAG_EMBEDDING_DIM=384

# Production (high quality, local)
RAG_EMBEDDING_PROVIDER=sentence_transformers
RAG_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

# Production (highest quality, API)
RAG_EMBEDDING_PROVIDER=gemini
RAG_EMBEDDING_MODEL=gemini-embedding-001
```

## Embedding Providers

### 1. Hash Embedder (Default for Dev/Test)

Dependency-free, deterministic feature hashing:

```python
class HashEmbedder(Embedder):
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _features(self, text: str) -> list[str]:
        """Create word uni/bi-grams + char trigrams."""
        words = re.findall(r"\w+", text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            w = f"#{w}#"
            feats += [w[i : i + 3] for i in range(len(w) - 2)]
        return feats

    def _embed(self, texts, is_query):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._features(t):
                h = zlib.crc32(f.encode())
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return out
```

**Characteristics**:
- ✅ No dependencies
- ✅ Deterministic (same text → same vector)
- ❌ No semantic meaning
- ❌ Lower quality than ML models

**Use for**: Development, testing, CI/CD

### 2. Sentence Transformers (Default for Production)

Local models with high quality:

```python
class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model: str, batch_size: int, query_prefix: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = model
        self.batch_size = batch_size
        self.query_prefix = query_prefix

    def _embed(self, texts, is_query):
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        return np.asarray(
            self.model.encode(
                texts, 
                batch_size=self.batch_size, 
                normalize_embeddings=True,
                show_progress_bar=False
            ),
            dtype=np.float32
        )
```

**Model Options**:
- `BAAI/bge-small-en-v1.5` (default, 384-dim)
- `BAAI/bge-base-en-v1.5` (higher quality, 768-dim)
- `sentence-transformers/all-MiniLM-L6-v2` (lightweight)

**Characteristics**:
- ✅ High quality
- ✅ Local execution (no API costs)
- ❌ Model download (50-500MB)
- ❌ CPU/GPU memory usage

**Use for**: Production when API costs matter

### 3. Voyage AI (Commercial)

Hosted embeddings with high quality:

```python
class VoyageEmbedder(Embedder):
    def __init__(self, model: str, batch_size: int):
        import voyageai
        self.client = voyageai.Client()
        self.name = model
        self.batch_size = min(batch_size, 128)
        self.dim = len(self.client.embed(["probe"], model=model).embeddings[0])

    def _embed(self, texts, is_query):
        vecs = []
        for i in range(0, len(texts), self.batch_size):
            r = self.client.embed(
                texts[i : i + self.batch_size], 
                model=self.name,
                input_type="query" if is_query else "document"
            )
            vecs.extend(r.embeddings)
        return np.asarray(vecs, dtype=np.float32)
```

**Characteristics**:
- ✅ High quality
- ✅ No local compute
- ❌ API costs
- ❌ External dependency

**Use for**: Production when quality matters more than cost

### 4. Gemini Embeddings (Commercial)

Google's embedding model:

```python
class GeminiEmbedder(Embedder):
    def __init__(self, api_key: str, model: str, dim: int, batch_size: int):
        from google import genai
        from google.genai import types
        self.client = genai.Client(api_key=api_key)
        self.name = f"{model}-{dim}"
        self.model = model
        self.dim = dim
        self.batch_size = min(batch_size, 100)

    def _embed(self, texts, is_query):
        task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        vecs = []
        for i in range(0, len(texts), self.batch_size):
            r = self.client.models.embed_content(
                model=self.model,
                contents=texts[i : i + self.batch_size],
                config=self.types.EmbedContentConfig(
                    task_type=task, 
                    output_dimensionality=self.dim
                ),
            )
            vecs.extend(e.values for e in r.embeddings)
        return np.asarray(vecs, dtype=np.float32)
```

**Characteristics**:
- ✅ High quality (gemini-embedding-001)
- ✅ Single API key for LLM + embeddings
- ❌ API costs
- ❌ External dependency

**Use for**: When already using Gemini LLM

## Embedding Cache

### Persistent Caching

```python
class CachedEmbedder(Embedder):
    def __init__(self, inner: Embedder, path: Path):
        self.inner = inner
        self.name, self.dim = inner.name, inner.dim
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        keys = [sha256(f"{self.name}\x00{t}") for t in texts]
        out = [None] * len(texts)
        
        with self._lock:
            # Check cache
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                rows = self._db.execute(
                    f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(batch))})", 
                    batch
                ).fetchall()
                found = {k: np.frombuffer(v, dtype=np.float32) for k, v in rows}
                for j, k in enumerate(batch):
                    if k in found:
                        out[i + j] = found[k]
        
        # Embed missing
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            fresh = self.inner.embed_documents([texts[i] for i in missing])
            with self._lock:
                self._db.executemany(
                    "INSERT OR REPLACE INTO emb VALUES (?, ?)",
                    [(keys[i], fresh[n].tobytes()) for n, i in enumerate(missing)],
                )
                self._db.commit()
            for n, i in enumerate(missing):
                out[i] = fresh[n]
        
        return np.vstack(out).astype(np.float32)
```

### Cache Key

```python
key = sha256(f"{model_name}\x00{text}")
```

**Why**: Text hash + model name ensures cache invalidation on model change.

## Vector Storage

### Local Store (Default)

In-memory numpy arrays with atomic persistence:

```python
class LocalStore:
    def __init__(self, path: Path, dim: int):
        self.path = path
        self.dim = dim
        self._lock = threading.RLock()
        self._vectors: np.ndarray | None = None
        self._id_map: dict[str, int] = {}  # chunk_id → index
        self._ids: list[str] = []          # index → chunk_id
        self._load()

    def upsert(self, ids: list[str], vectors: np.ndarray):
        with self._lock:
            if self._vectors is None:
                self._vectors = vectors.astype(np.float32)
            else:
                self._vectors = np.vstack([self._vectors, vectors]).astype(np.float32)
            
            for id_ in ids:
                self._id_map[id_] = len(self._ids)
                self._ids.append(id_)
            
            self._persist()

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Cosine similarity search."""
        if self._vectors is None or len(self._vectors) == 0:
            return []
        
        norms = np.linalg.norm(self._vectors, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = self._vectors / norms
        
        query_norm = query / (np.linalg.norm(query) + 1e-9)
        scores = normalized @ query_norm
        
        top_k_idx = np.argsort(-scores)[:k]
        return [(self._ids[i], scores[i]) for i in top_k_idx if scores[i] > 0]
```

### Qdrant (Production)

Vector database with HNSW indexing:

```python
class QdrantStore:
    def __init__(self, url: str, api_key: str | None, collection: str, dim: int):
        from qdrant_client import QdrantClient
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection = collection
        self.client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def upsert(self, ids: list[str], vectors: np.ndarray, payloads: list[dict]):
        self.client.upsert(
            collection_name=self.collection,
            points=[
                PointStruct(id=i, vector=v.tolist(), payload=p)
                for i, v, p in zip(ids, vectors, payloads)
            ],
        )

    def search(self, query: np.ndarray, k: int, filter: dict) -> list[tuple[str, float]]:
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query.tolist(),
            limit=k,
            filter=Filter(**filter),
        )
        return [(r.id, r.score) for r in results]
```

**Benefits**:
- HNSW indexing (fast search)
- Payload filtering (ACL)
- Multi-replica support
- Persistent storage

## Indexing Pipeline

```python
class Index:
    def __init__(self, settings: Settings):
        self.embedder = build_embedder(settings)
        self.vectors = build_vector_store(settings, self.embedder.dim)
        self.bm25 = build_bm25_store(settings)
        self.registry = build_registry(settings)
        self.write_lock = threading.Lock()

    def add_chunks(self, chunks: list[Chunk]):
        """Add chunks to all stores."""
        # 1. Embed chunks
        texts = [c.embed_text or c.text for c in chunks]
        vectors = self.embedder.embed_documents(texts)
        
        # 2. Upsert vectors
        self.vectors.upsert(
            ids=[c.chunk_id for c in chunks],
            vectors=vectors,
            payloads=[{"doc_id": c.doc_id, **c.metadata} for c in chunks],
        )
        
        # 3. Add to BM25
        texts_for_bm25 = [c.text for c in chunks]
        self.bm25.add_texts(texts_for_bm25, ids=[c.chunk_id for c in chunks])
        
        # 4. Register in metadata store
        self.registry.upsert_document(
            doc_id=chunks[0].doc_id,
            chunk_ids=[c.chunk_id for c in chunks],
            # ... other metadata
        )
```

## Tokenization

### Why Count Tokens?

LLMs have token limits. Chunking must respect:

1. **Embedding model token limit** (e.g., 512 tokens for BGE)
2. **LLM context window** (e.g., 128K for Gemini)

### Token Counting

```python
def count_tokens(text: str) -> int:
    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-4")
    return len(enc.encode(text))
```

### Chunk Budget Calculation

```python
header_budget = count_tokens(heading) + 16  # 16 = buffer
size = max(64, cfg.chunk_size - header_budget)
```

## Configuration

```python
# rag/config.py
embedding_provider: Literal["sentence_transformers", "voyage", "gemini", "hash"] = "sentence_transformers"
embedding_model: str = "BAAI/bge-small-en-v1.5"
embedding_dim: int = 384  # For hash provider; Gemini supports dimensionality reduction
embedding_batch_size: int = 64
embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
```

## Performance Optimization

### 1. Batching

```python
# Process 64 texts at once
for i in range(0, len(texts), batch_size):
    batch = texts[i : i + batch_size]
    batch_vectors = model.encode(batch)
```

### 2. Parallel Processing

```python
# In ingestion pipeline
with ThreadPoolExecutor(max_workers=4) as pool:
    futs = {pool.submit(self._prepare, it): it for it in todo}
    for f in as_completed(futs):
        # Process completed chunks
```

### 3. Cache Warming

```python
# Pre-embed known texts during idle time
cache = {}
for text in known_texts:
    if not cache_exists(text):
        embed_and_cache(text)
```

## Quality Considerations

### 1. Normalization

All embeddings are L2-normalized for cosine similarity:

```python
def l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)
```

### 2. Query Prefix

Sentence Transformers use a prefix for queries:

```python
if is_query and self.query_prefix:
    texts = [self.query_prefix + t for t in texts]
```

### 3. Task Type (Gemini)

Gemini embeddings use different task types:

```python
task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
```

## Testing

### Unit Tests

```python
def test_hash_embedding_deterministic():
    embedder = HashEmbedder()
    v1 = embedder.embed_documents(["test"])[0]
    v2 = embedder.embed_documents(["test"])[0]
    assert np.array_equal(v1, v2)

def test_embedding_cache():
    inner = HashEmbedder()
    cache = CachedEmbedder(inner, Path("test_cache.db"))
    
    # First call
    v1 = cache.embed_documents(["test"])
    assert cache._db.execute("SELECT COUNT(*) FROM emb").fetchone()[0] == 1
    
    # Second call (cached)
    v2 = cache.embed_documents(["test"])
    assert cache._db.execute("SELECT COUNT(*) FROM emb").fetchone()[0] == 1
    assert np.array_equal(v1, v2)
```

## Migration Guide

### Changing Embedding Provider

1. Update config:
   ```python
   RAG_EMBEDDING_PROVIDER=voyage
   RAG_EMBEDDING_MODEL=voyage-2
   ```

2. Re-index:
   ```bash
   python -m rag.cli ingest data/docs --rebuild
   ```

3. Update embedding dimension in code (if needed)

### Changing Model

1. Update `embedding_model` config
2. Ensure `embedding_dim` matches new model
3. Re-index (embedding dimensions may differ)

## Summary

| Provider | Quality | Cost | Speed | Use Case |
|----------|---------|------|-------|----------|
| Hash | Low | Free | Fast | Dev/Test |
| Sentence Transformers | High | Free | Medium | Production (local) |
| Voyage | High | $$$ | Medium | Production (API) |
| Gemini | High | $$ | Medium | Gemini users |

**Best Practice**: Start with hash for development, migrate to Sentence Transformers or Voyage for production.