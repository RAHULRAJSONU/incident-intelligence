# Dense vs Sparse Search

## Overview

Hybrid retrieval combines two complementary search methods:

- **Dense Search**: Semantic similarity using vector embeddings
- **Sparse Search**: Keyword matching using BM25

## 🧪 Practical Lab: Dense vs Sparse Search

### Mini-Project: Build Your Own Hybrid Retriever

**Goal**: Implement dense (embeddings) + sparse (BM25) retrieval and fuse results with RRF.

**Steps**:

1. Index 10 sample documents
2. Implement `_dense(text)` using embeddings
3. Implement `_sparse(text)` using BM25
4. Fuse with Reciprocal Rank Fusion (RRF)

**Test Query**:
```python
query = "refund policy"
# Dense should find: "30-day money-back guarantee", "How to request a refund"
# Sparse should find: "refund policy", "refund request form"
# Hybrid should find both
```

---

### Exercise 1: Dense Only vs Sparse Only

**Try**: Search the same query with dense-only and sparse-only.

| Query | Dense Result | Sparse Result |
|-------|--------------|---------------|
| "car purchase" | "automobile financing", "vehicle loan" | (empty or low score) |
| "API key generation" | (semantic matches) | "API key", "generate token" |

**Question**: When does sparse outperform dense?

---

### Exercise 2: Hybrid Weight Tuning

**Goal**: Find optimal weights for dense vs sparse.

**Try**:
```python
# Weights to test:
dense_weight, sparse_weight = (1.0, 1.0)  # Default
dense_weight, sparse_weight = (0.8, 0.2)  # Favor dense
dense_weight, sparse_weight = (0.2, 0.8)  # Favor sparse
```

**Metric**: Recall@5 = % of relevant docs found in top 5 results.

---

### Exercise 3: Query Transformations

**Goal**: Test multi-query and HyDE.

**Try**: Generate 3 query variants for "How do I reset my password?":

```python
variants = [
    "password recovery procedure",
    "account access reset",
    "forgot login credentials"
]
```

**Compare**: Single query vs multi-query retrieval quality.

---

### Debugging Tips

- **Zero scores**: Check if embeddings are normalized
- **Sparse dominates**: Lower `sparse_top_k` or weight
- **No overlap**: Increase `dense_top_k` and `sparse_top_k`

---

## Performance Benchmarks

| Method | Latency | Quality | Memory |
|--------|---------|---------|--------|
| Dense | 50ms | High | High (vectors) |
| Sparse | 10ms | Medium | Low |
| Hybrid | 60ms | Highest | Medium |

**Tip**: For low-latency apps, use sparse-only with keyword boost.

## Dense Search (Vector Search)

### How It Works

1. **Query Embedding**: Convert query to vector
2. **Similarity Search**: Find closest vectors in index
3. **Ranking**: By cosine similarity

### Example

```python
# Query: "How do I reset my password?"
query_embedding = embed("How do I reset my password?")  # [0.1, 0.3, -0.2, ...]

# Search in vector store
results = vector_store.search(
    query=query_embedding, 
    k=40
)

# Returns chunks with similar semantic meaning
# e.g., "Password recovery procedure", "Account access reset"
```

### Implementation

```python
def _dense(self, text: str, flt: SearchFilter) -> list[ScoredChunk]:
    vec = self.index.embedder.embed_query(text)
    return self.index.vectors.search(vec, self.s.dense_top_k, flt)
```

### Pros

✅ **Semantic understanding**: Finds conceptually similar results
✅ **Handles synonyms**: "car" matches "automobile"
✅ **Handles misspellings**: Context can compensate
✅ **Handles paraphrases**: Different wording, same meaning

### Cons

❌ **No exact matching**: Doesn't find exact term matches
❌ **Embedding quality dependent**: Garbage in, garbage out
❌ **No control over vocabulary**: Can't emphasize specific terms
❌ **Slower**: Requires vector computation and search

### Use Cases

- General semantic search
- Paraphrased queries
- Conceptual questions
- Multilingual retrieval

---

## Sparse Search (BM25)

### How It Works

1. **Tokenization**: Split text into words
2. **Inverse Document Frequency (IDF)**: Weight rare terms more
3. **Term Frequency (TF)**: Weight term frequency in document
4. **Scoring**: Combine TF and IDF

### Example

```python
# Query: "API key generation"
# Documents:
#   Doc 1: "Generate API keys for your application" (3 tokens match)
#   Doc 2: "Your API key is displayed once" (2 tokens match)
#   Doc 3: "How to reset password" (0 tokens match)

bm25_scores = {
    "Doc 1": 2.8,  # High score: 3 matches, rare terms
    "Doc 2": 1.5,  # Medium score: 2 matches
    "Doc 3": 0.0   # No match
}
```

### Implementation

```python
def sparse_search(index: BM25, vectors: VectorStore, 
                  query: str, k: int, flt: SearchFilter) -> list[ScoredChunk]:
    # Tokenize query
    tokens = query.split()
    
    # Score documents
    scores = index.get_scores(tokens)
    
    # Get top-k
    top_indices = np.argsort(-scores)[:k]
    
    # Convert to ScoredChunks
    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            chunk_id = vectors.ids[idx]
            results.append(ScoredChunk(
                chunk=vectors.get_chunk(chunk_id),
                score=scores[idx]
            ))
    return results
```

### BM25 Formula

```
score(q, d) = Σ IDF(q_i) * TF(q_i, d) * (k1 + 1) / (TF(q_i, d) + k1 * (1 - b + b * |d|/avgdl))

where:
- q_i: query terms
- d: document
- |d|: document length
- avgdl: average document length
- k1, b: tuning parameters (k1=1.5, b=0.75 typical)
```

### Pros

✅ **Exact matching**: Finds exact term matches
✅ **Fast**: Inverted index lookup
✅ **Controlled**: You can boost specific terms
✅ **No embeddings needed**: Works with raw text

### Cons

❌ **No semantic understanding**: "car" ≠ "automobile"
❌ **Sensitive to wording**: Must match query terms
❌ **No handling of synonyms**: Each synonym is separate
❌ **No context awareness**: Can't infer meaning

### Use Cases

- Exact term search (e.g., "E-4012", "CVE-2024-1234")
- Code search
- Proper nouns (names, IDs, paths)
- When embeddings aren't available

---

## Comparison

| Aspect | Dense Search | Sparse Search (BM25) |
|--------|-------------|---------------------|
| **Basis** | Semantic similarity | Keyword frequency |
| **Tokens** | Word embeddings | Inverted index |
| **Synonyms** | ✅ Handles | ❌ Doesn't |
| **Exact Match** | ❌ Weak | ✅ Strong |
| **Speed** | Medium | Fast |
| **Memory** | High (vectors) | Low (index) |
| **Embeddings** | Required | Not required |
| **Best For** | Concepts, questions | IDs, terms, code |

### Example: "reset password"

**Dense Search** finds:
- "How to recover account access"
- "Password reset procedure"
- "I forgot my login credentials"

**Sparse Search** finds:
- "Reset your password at example.com/reset"
- "Password reset: Enter email"
- "How to change password?"

**Hybrid** combines both for best results.

---

## When to Use Each

### Dense Only (`retrieval_mode: dense`)

- High-quality embeddings available
- Queries are paraphrased/semantic
- Synonyms matter
- Content is natural language

### Sparse Only (`retrieval_mode: sparse`)

- Exact terms critical (IDs, codes)
- No embeddings available
- Code documentation
- Technical specifications

### Hybrid (`retrieval_mode: hybrid` - Default)

- Best of both worlds
- Robust to query variations
- Handles both semantic and exact matches
- Recommended for most use cases

---

## Query Transformations

### Multi-Query Paraphrasing

Generate multiple query variants for dense search:

```python
# Original: "How do I reset my password?"
variants = [
    "password recovery procedure",
    "account access reset",
    "forgot login credentials"
]

# Search each variant
results = []
for query in variants:
    results.extend(_dense(query))
```

**Why**: Covers different ways users might phrase the same question.

### HyDE (Hypothetical Document Embeddings)

Generate a hypothetical document that would answer the query:

```python
# Query: "How do I reset my password?"
hypothetical_doc = llm.complete(
    system="Write a section of a manual.",
    prompt=f"Write the section about {query}.",
    max_tokens=300
)

# Embed the hypothetical document (not the query)
vec = embed(hypothetical_doc)
results = search(vec)
```

**Why**: Helps when query is short or ambiguous.

---

## Implementation in NaiveRAG

```python
class HybridRetriever:
    def __init__(self, settings: Settings, index: Index):
        self.s = settings
        self.index = index

    def _dense(self, text: str, flt: SearchFilter) -> list[ScoredChunk]:
        vec = self.index.embedder.embed_query(text)
        return self.index.vectors.search(vec, self.s.dense_top_k, flt)

    def _sparse(self, text: str, flt: SearchFilter) -> list[ScoredChunk]:
        return sparse_search(self.index.bm25, self.index.vectors, 
                            text, self.s.sparse_top_k, flt)

    async def retrieve(self, plan: QueryPlan, flt: SearchFilter):
        tasks = []
        
        # Dense search for each query variant
        for i, q in enumerate(plan.variants):
            w = self.s.dense_weight * (1.0 if i == 0 else 0.6)
            tasks.append((f"dense_{i}", w, self._dense(q, flt)))
        
        # HyDE (if enabled)
        if plan.hyde_passage:
            tasks.append(("hyde", 0.6, self._dense_doc_vector(plan.hyde_passage, flt)))
        
        # Sparse search
        tasks.append(("sparse", self.s.sparse_weight, 
                     self._sparse(plan.keyword_query, flt)))
        
        # Execute in parallel
        results = await asyncio.gather(*(t[2] for t in tasks))
        lists = [(name, w, res) for (name, w, _), res in zip(tasks, results)]
        
        # Fuse with RRF (see 03-rrf.md)
        fused = reciprocal_rank_fusion(lists, k=self.s.rrf_k)
        return fused
```

---

## Configuration

```python
# rag/config.py
retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
dense_top_k: int = 40        # Results per dense query
sparse_top_k: int = 40       # Results from BM25
dense_weight: float = 1.0    # Weight for dense search
sparse_weight: float = 1.0   # Weight for sparse search
```

### Recommended Values

| Mode | dense_top_k | sparse_top_k | dense_weight | sparse_weight |
|------|-------------|--------------|--------------|---------------|
| Dense only | 40 | - | 1.0 | - |
| Sparse only | - | 40 | - | 1.0 |
| Hybrid | 40 | 40 | 1.0 | 1.0 |

### Tuning Guide

1. **Start with defaults**: 40/40, weights 1.0/1.0
2. **Monitor recall@k**: What % of relevant docs are found?
3. **Adjust top_k**: Increase if recall is low
4. **Adjust weights**: If one retriever dominates

---

## Testing

### Unit Tests

```python
def test_dense_search_semantic():
    embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    
    # Query
    vec = embedder.embed_query("car purchase")
    
    # Documents
    docs = [
        ("doc1", "buying a vehicle"),
        ("doc2", "automobile financing"),
        ("doc3", "baking recipes"),
    ]
    
    # Search should rank doc1, doc2 higher
    results = search(vec, docs)
    assert "doc1" in results[:2]
    assert "doc3" not in results[:2]

def test_sparse_search_exact():
    bm25 = BM25()
    bm25.add_texts(["API key generation", "Password reset"])
    
    scores = bm25.get_scores(["API", "key"])
    assert scores[0] > scores[1]  # "API key generation" should score higher
```

### Integration Tests

1. Query with synonyms → verify dense search finds matches
2. Query with exact terms → verify sparse search finds matches
3. Hybrid query → verify both methods contribute

---

## Summary

| Strategy | Best For | When to Use |
|----------|----------|-------------|
| Dense | Concepts, semantics | Natural language queries |
| Sparse | Exact terms, IDs | Code, technical specs |
| Hybrid | Both | Default, most use cases |

**Pro Tip**: Hybrid retrieval is robust and handles varied queries well. Start with that, then tune based on your data.