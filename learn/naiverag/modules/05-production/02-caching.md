# Caching Strategy

## Overview

NaiveRAG implements multi-level caching to improve performance and reduce LLM costs. This guide covers response caching, embedding caching, and cache invalidation.

## 🧪 Practical Lab: Caching

### Mini-Project: Build a Response Cache

**Goal**: Implement TTL-based caching for RAG responses.

**Cache Key**:
```python
key = sha256(f"{tenant}:{groups}:{query}:{filters}:{index_version}")
```

**Steps**:

1. Implement `TTLCache` with `get(key)` and `set(key, answer)`
2. Add TTL expiration check
3. Test cache hit vs miss scenarios

**Test Cases**:
```python
# Hit
query = "What is your refund policy?"
cache.set(key, answer1)
assert cache.get(key) == answer1  # Hit!

# Miss (different query)
cache.get("different query")  # None

# Expired
cache.set(key, answer2, ttl=1)
time.sleep(2)
assert cache.get(key) is None  # Expired
```

---

### Exercise 1: Cache Invalidation

**Goal**: Understand how index version invalidates cache.

**Try**: Upload a new document → `index_version++` → old cache keys become invalid.

**Question**: If you change `index_version`, do old queries return stale answers?

---

### Exercise 2: Embedding Cache

**Goal**: Build a simple SQLite-based embedding cache.

**Try**:
1. Store `{hash(text): embedding}` in SQLite
2. On embed request, check cache first
3. Only compute if missing

**Test**: Same text twice → should use cached embedding (no recomputation).

---

### Debugging Tips

- **Log cache hits/misses**: Helps identify tuning opportunities
- **Check TTL**: Is cache expiring too soon? Increase `cache_ttl_s`
- **Verify key format**: Are `tenant` and `groups` included?

---

## When Caching Fails (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Stale answers | Cache too long | Decrease TTL (e.g., 3600 → 1800) |
| No cache hits | Key format wrong | Add `index_version`, `filters` |
| High memory use | Cache too big | Decrease `max_entries` |

---

## Bonus Challenge: Distributed Cache

**Goal**: Replace in-memory cache with Redis.

**Try**: Implement `RedisCache` class that uses `redis-py` for `get()` and `setex()`.

## Two-Level Caching

### 1. Response Cache

Stores complete RAG responses for identical queries.

### 2. Embedding Cache

Stores document embeddings for efficient re-indexing.

## Response Cache

### Cache Key

```python
def cache_key(
    tenant: str,
    groups: list[str],
    query: str,
    filters: dict[str, Any],
    index_version: str,
) -> str:
    """Create cache key for a query."""
    
    # Normalize query
    normalized_query = normalize(query)
    
    # Create key
    key = f"{tenant}:{sorted(groups)}:{normalized_query}:{filters}:{index_version}"
    
    return sha256(key)
```

### Why These Components?

| Component | Purpose |
|-----------|---------|
| `tenant` | Tenant isolation (different tenants = different data) |
| `groups` | ACL groups (access different documents) |
| `query` | Query text (same query = same answer) |
| `filters` | Additional filters (doc_ids, metadata) |
| `index_version` | Document changes invalidate cache |

### Cache Lookup

```python
class TTLCache:
    def __init__(self, max_entries: int, ttl_s: int):
        self._cache: dict[str, Answer] = {}
        self._max_entries = max_entries
        self._ttl_s = ttl_s
    
    def get(self, key: str) -> Answer | None:
        """Get cached answer, None if expired or missing."""
        
        if key not in self._cache:
            return None
        
        answer: Answer = self._cache[key]
        
        # Check TTL
        if answer.cached and answer.created_at:
            age = time.time() - answer.created_at
            if age > self._ttl_s:
                del self._cache[key]
                return None
        
        return answer
    
    def set(self, key: str, answer: Answer) -> None:
        """Cache an answer with TTL."""
        
        # Enforce max entries (LRU eviction)
        if len(self._cache) >= self._max_entries:
            # Remove oldest entry
            oldest_key = min(self._cache.keys(), 
                           key=lambda k: self._cache[k].created_at or 0)
            del self._cache[oldest_key]
        
        self._cache[key] = answer
```

### Cache Integration

```python
async def stream(self, query: str, principal: Principal, ...):
    # ... auth, guardrails ...
    
    # Build cache key
    key = cache_key(
        tenant=principal.tenant_id,
        groups=principal.groups,
        query=query,
        filters=filters,
        index_version=self.index.version,
    )
    
    # Check cache (only for fresh queries, no history)
    if use_cache and not history:
        hit = self.cache.get(key)
        if hit is not None:
            # Stream cached answer
            yield {"type": "meta", "cached": True, ...}
            yield {"type": "text", "text": hit.answer}
            yield {"type": "done", "answer": hit.model_dump()}
            return
    
    # Cache miss - normal query flow
    # ...
    
    # Cache the answer (if grounded)
    if answer.grounded:
        self.cache.set(key, answer)
```

### Streaming Cached Answers

```python
# For cached answers, still stream
async def stream_cached_answer(answer: Answer):
    yield {"type": "meta", "cached": True, ...}
    
    # Stream answer in chunks (for consistency)
    for i in range(0, len(answer.answer), 100):
        chunk = answer.answer[i:i+100]
        yield {"type": "text", "text": chunk}
    
    yield {"type": "done", "answer": answer.model_dump()}
```

## Embedding Cache

### Purpose

Store document embeddings to avoid re-computing during:
- Document updates
- Re-indexing
- Development/debugging

### Cache Storage

```python
class CachedEmbedder(Embedder):
    def __init__(self, inner: Embedder, path: Path):
        self.inner = inner
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)"
        )
    
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        keys = [sha256(f"{self.name}\x00{t}") for t in texts]
        out = [None] * len(texts)
        
        # Check cache
        with self._lock:
            for i in range(0, len(keys), 500):
                batch = keys[i:i+500]
                rows = self._db.execute(
                    f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(batch))})",
                    batch
                ).fetchall()
                found = {k: np.frombuffer(v, dtype=np.float32) for k, v in rows}
                
                for j, k in enumerate(batch):
                    if k in found:
                        out[i+j] = found[k]
        
        # Embed missing
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            fresh = self.inner.embed_documents([texts[i] for i in missing])
            
            with self._lock:
                self._db.executemany(
                    "INSERT OR REPLACE INTO emb VALUES (?, ?)",
                    [(keys[i], fresh[n].tobytes()) for n, i in enumerate(missing)]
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

## Cache Invalidation

### 1. Index Version

```python
class Index:
    def __init__(self, ...):
        self._version = 0
    
    def increment_version(self):
        self._version += 1
    
    @property
    def version(self) -> str:
        return f"{self._version}"
```

### 2. Document Changes

```python
# When documents are added/updated/deleted
def add_document(self, doc: Document):
    # ... add to stores ...
    
    # Increment index version
    self.increment_version()
```

### 3. Cache Key Includes Version

```python
key = cache_key(
    tenant=tenant,
    groups=groups,
    query=query,
    filters=filters,
    index_version=self.index.version,  # ← Version in key
)

# When documents change, index_version changes
# Old cache keys become invalid
```

## Cache Statistics

### Metrics

```python
class CacheStats:
    def __init__(self):
        self.hits = 0
        self.misses = 0
    
    def record_hit(self):
        self.hits += 1
    
    def record_miss(self):
        self.misses += 1
    
    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
```

### Logging

```python
# In service.py
if key is not None and hit is not None:
    QUERY_COUNT.labels(status="ok", cached="true").inc()
    yield {"type": "meta", "cached": True, ...}
else:
    QUERY_COUNT.labels(status="ok", cached="false").inc()
    # ... normal flow ...
```

## Cache Size Management

### LRU Eviction

```python
class TTLCache:
    def __init__(self, max_entries: int, ttl_s: int):
        self._max_entries = max_entries
        # ... other init ...
    
    def set(self, key: str, answer: Answer):
        if len(self._cache) >= self._max_entries:
            # Remove oldest entry
            oldest_key = min(self._cache.keys(),
                           key=lambda k: self._cache[k].created_at or 0)
            del self._cache[oldest_key]
        
        self._cache[key] = answer
```

### Configuration

```python
# rag/config.py
cache_max_entries: int = 5000  # RAG_CACHE_MAX_ENTRIES
cache_ttl_s: int = 3600        # RAG_CACHE_TTL_S (1 hour)
```

## Production Caching

### Redis Integration

```python
# For distributed deployments
import redis

class RedisCache:
    def __init__(self, redis_url: str, ttl_s: int):
        self._redis = redis.from_url(redis_url)
        self._ttl_s = ttl_s
    
    def get(self, key: str) -> Answer | None:
        data = self._redis.get(key)
        if data:
            return Answer.model_validate_json(data)
        return None
    
    def set(self, key: str, answer: Answer):
        self._redis.setex(
            key,
            self._ttl_s,
            answer.model_dump_json()
        )
```

### Usage

```python
# In production
if os.environ.get("REDIS_URL"):
    cache = RedisCache(os.environ["REDIS_URL"], ttl_s=3600)
else:
    cache = TTLCache(max_entries=5000, ttl_s=3600)
```

## Best Practices

### 1. Cache Only Grounded Answers

```python
if answer.grounded:
    self.cache.set(key, answer)
```

**Why**: Un-grounded answers (abstentions) may change if new documents are added.

### 2. Include All Query Parameters

```python
key = cache_key(
    tenant=tenant,
    groups=groups,
    query=query,
    filters=filters,  # ← Include filters
    index_version=version,
)
```

**Why**: Different filters = different document sets = different answers.

### 3. Set Reasonable TTL

```python
# 1 hour is typical
cache_ttl_s: int = 3600
```

**Trade-off**: Shorter TTL = fresher data, higher LLM cost.

### 4. Monitor Cache Hit Rate

```python
# Log hit rate
log_event("cache_stats", 
          hits=cache_stats.hits, 
          misses=cache_stats.misses,
          hit_rate=cache_stats.hit_rate)
```

**Target**: >50% hit rate for production.

## Testing

### Unit Tests

```python
def test_response_cache_hit():
    cache = TTLCache(max_entries=100, ttl_s=3600)
    
    key = cache_key(tenant="acme", groups=["public"], query="test", 
                   filters={}, index_version="1")
    
    answer = Answer(answer="Test answer", citations=[], grounded=True, 
                   request_id="1", latency_ms={})
    
    # Store answer
    cache.set(key, answer)
    
    # Retrieve
    hit = cache.get(key)
    assert hit is not None
    assert hit.answer == "Test answer"

def test_cache_invalidates_on_index_change():
    cache = TTLCache(max_entries=100, ttl_s=3600)
    
    key = cache_key(tenant="acme", groups=["public"], query="test", 
                   filters={}, index_version="1")
    
    answer = Answer(answer="Old answer", citations=[], grounded=True, 
                   request_id="1", latency_ms={})
    cache.set(key, answer)
    
    # Index version changes
    key_new = cache_key(tenant="acme", groups=["public"], query="test", 
                       filters={}, index_version="2")
    
    # Old cache entry not returned
    hit = cache.get(key_new)
    assert hit is None
```

### Integration Tests

1. **Cache Hit**:
   - Query same question twice
   - Verify second query is cached

2. **Cache Miss**:
   - Query different question
   - Verify cache miss and normal flow

3. **Cache Invalidation**:
   - Upload new document
   - Query same question
   - Verify cache invalidated (index version changed)

## Summary

| Cache Type | Purpose | Key Components |
|------------|---------|----------------|
| **Response Cache** | Store complete answers | tenant, groups, query, filters, index_version |
| **Embedding Cache** | Store document embeddings | model name, text hash |

### Cache Flow

```
Query
    ↓
Check response cache?
    ↓ YES
Stream cached answer
    ↓ NO
Execute query → LLM → Answer
    ↓
Store in cache (if grounded)
```

**Pro Tip**: Response caching is the easiest way to reduce LLM costs. Always enable in production, but remember that new documents will invalidate the cache.