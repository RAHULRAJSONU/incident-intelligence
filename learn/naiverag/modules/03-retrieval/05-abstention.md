# Relevance Gate & Abstention

## Overview

Abstention is a safety mechanism that prevents the LLM from answering when no relevant context is found. Instead of hallucinating, the system returns "not found".

## 🧪 Practical Lab: Abstention & Relevance Gates

### Mini-Project: Build a Relevance Gate

**Goal**: Create a function that decides whether to call LLM based on retrieval scores.

**Formula**:
```
if best_dense >= 0.2 OR best_sparse >= 8.0:
    proceed_to_llm()
else:
    abstain()
```

**Steps**:

1. Simulate retrieval scores (dense: [0.1, 0.15], sparse: [3.0, 5.0])
2. Implement `should_proceed(dense_scores, sparse_scores)`
3. Test with queries: "refund policy" (should proceed) vs "capital of Mars" (should abstain)

---

### Exercise 1: Threshold Tuning

**Goal**: See how thresholds affect abstention.

**Try**:
| Threshold | Effect |
|-----------|--------|
| dense: 0.1, sparse: 4.0 | More abstentions (strict) |
| dense: 0.3, sparse: 12.0 | Fewer false positives |
| dense: 0.1, sparse: 8.0 | Balanced (default) |

**Task**: With strict thresholds, how many relevant queries get blocked?

---

### Exercise 2: Simulate Abstention

**Goal**: Build a test harness for abstention.

**Try**:
1. Prepare 10 queries: 5 answerable, 5 not in knowledge base
2. Run retrieval, check scores
3. Count abstentions vs false abstentions

**Metrics**:
- **True abstention**: Query not answerable, abstained
- **False abstention**: Query answerable, but abstained (bad!)
- **Missed**: Query answerable, but LLM called with weak context

---

### Debugging Tips

- **Always abstain**: Increase thresholds (e.g., dense 0.1 → 0.3)
- **Never abstain**: Decrease thresholds (e.g., sparse 8.0 → 4.0)
- **Monitor**: Log abstention rate; target <10% for well-indexed content

---

## When Abstention Fails (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Too many abstentions | Thresholds too high | Decrease dense to 0.1, sparse to 4.0 |
| Too few abstentions | Thresholds too low | Increase dense to 0.3-0.4, sparse to 10-12 |
| False abstentions | Embedding quality poor | Improve embedding model or re-index |

---

## Bonus Challenge: Smart Abstention

**Goal**: Combine abstention with query suggestions.

**Idea**: If abstained, generate 3 query variants and re-search.

**Try**: Implement `suggest_rephrasing(query)` using LLM to generate alternative phrasings.

## The Problem

Without abstention:

```
Query: "What is the capital of Mars?"

Retrieved context:
- "The capital of France is Paris."
- "Paris is known for the Eiffel Tower."

LLM Response:
"The capital of Mars is Olympus Mons Base." ← Hallucination!
```

## Abstention Solution

With abstention:

```
Query: "What is the capital of Mars?"

Retrieved context:
- "The capital of France is Paris."
- "Paris is known for the Eiffel Tower."

Relevance check: ❌ No relevant results
LLM Response: "I couldn't find information about this in the knowledge base."
```

## Two-Stage Abstention

NaiveRAG implements abstention at two levels:

### 1. Retrieval-Level Abstention

Check relevance scores before calling LLM:

```python
# After retrieval, before generation
best_dense = max((r[0].score for n, _, r in lists if n.startswith("dense") and r), 
                 default=None)
best_sparse = max((r[0].score for n, _, r in lists if n == "sparse" and r), 
                  default=None)

dense_ok = best_dense is not None and best_dense >= self.s.abstain_min_dense
sparse_ok = best_sparse is not None and best_sparse >= self.s.abstain_min_sparse

if not (dense_ok or sparse_ok):
    return []  # Abstain - no relevant results!
```

### 2. Context-Level Abstention

Check if retrieved context is actually relevant to query:

```python
# In generation phase
if not results:
    answer = NO_ANSWER
else:
    answer = llm.generate(context=results, query=query)
```

## Configuration

```python
# rag/config.py
# Thresholds for abstention
abstain_min_dense: float = 0.2   # RAG_ABSTAIN_MIN_DENSE
abstain_min_sparse: float = 8.0  # RAG_ABSTAIN_MIN_SPARSE

# Default message when abstaining
NO_ANSWER = (
    "I couldn't find information about this in the knowledge base you have access to. "
    "Try rephrasing, or check that the relevant documents have been indexed."
)
```

## Dense Threshold Tuning

### For Gemini Embeddings

```python
abstain_min_dense: float = 0.2  # Default for gemini-embedding-001
```

**Why**: Gemini embeddings are normalized to unit vectors, so cosine similarity is in [0, 1]. Threshold of 0.2 means the best match is at least 20% similar to the query.

### For BGE Embeddings

```python
abstain_min_dense: float = 0.4  # Adjusted for bge-small-en-v1.5
```

**Why**: Different embedding models have different score distributions. Tune with eval set.

### Tuning Process

```python
# 1. Run retrieval on eval set
eval_results = []
for query, golden_docs in eval_set:
    candidates = retrieve(query)
    best_score = candidates[0].score if candidates else 0
    rel = golden_docs & set(c.chunk.doc_id for c in candidates)
    eval_results.append((best_score, rel))

# 2. Find optimal threshold
for threshold in [0.1, 0.2, 0.3, 0.4, 0.5]:
    hits = sum(1 for score, rel in eval_results 
               if score >= threshold and rel)
    misses = sum(1 for score, rel in eval_results 
                 if score >= threshold and not rel)
    precision = hits / (hits + misses) if (hits + misses) > 0 else 0
    print(f"Threshold {threshold}: precision={precision:.2f}")

# 3. Pick threshold with best precision/recall tradeoff
```

## Sparse Threshold Tuning

BM25 scores are on a different scale (unbounded, positive):

```python
abstain_min_sparse: float = 8.0  # Default
```

**Why**: BM25 scores depend on document length and term frequency. The default of 8.0 is a reasonable starting point for typical documents.

### Tuning Sparse Threshold

```python
# 1. Run BM25 on eval set
eval_results = []
for query, golden_docs in eval_set:
    scores = bm25.get_scores(query.split())
    best_score = max(scores) if scores else 0
    rel = golden_docs & top_docs(scores)
    eval_results.append((best_score, rel))

# 2. Find optimal threshold
for threshold in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]:
    hits = sum(1 for score, rel in eval_results 
               if score >= threshold and rel)
    misses = sum(1 for score, rel in eval_results 
                 if score >= threshold and not rel)
    print(f"Threshold {threshold}: hits={hits}, misses={misses}")
```

## When to Enable Abstention

### Enable (Default)

- ✅ Production systems
- ✅ User-facing applications
- ✅ When LLM may hallucinate
- ✅ Mixed content quality

### Disable (Not Recommended)

- ❌ Development/testing
- ❌ When you want LLM to answer anything
- ❌ Open-domain QA (but then abstention should be lower)

## Integration in Pipeline

```python
# In service.py - stream method
plan, results = await self.retrieve(query, principal, ...)

if plan.needs_retrieval and not results:
    # Abstain without spending LLM tokens.
    answer = Answer(answer=NO_ANSWER, citations=[], grounded=False, ...)
    yield {"type": "text", "text": NO_ANSWER}
    yield {"type": "done", "answer": answer.model_dump()}
    return
```

## Relevance Metrics

### Hit@K

```python
def hit_at_k(retrieved: list[str], golden: set[str], k: int) -> float:
    """Did any of the top-k results match a golden document?"""
    retrieved_k = retrieved[:k]
    return 1.0 if any(doc in golden for doc in retrieved_k) else 0.0
```

### Recall@K

```python
def recall_at_k(retrieved: list[str], golden: set[str], k: int) -> float:
    """What fraction of golden docs were in top-k?"""
    retrieved_k = set(retrieved[:k])
    hits = len(retrieved_k & golden)
    return hits / len(golden) if golden else 0.0
```

### MRR (Mean Reciprocal Rank)

```python
def reciprocal_rank(retrieved: list[str], golden: set[str]) -> float:
    """Reciprocal rank of first relevant doc."""
    for i, doc in enumerate(retrieved, start=1):
        if doc in golden:
            return 1.0 / i
    return 0.0

def mrr(results: list[list[str]], goldens: list[set[str]]) -> float:
    return np.mean([reciprocal_rank(r, g) for r, g in zip(results, goldens)])
```

### nDCG (Normalized Discounted Cumulative Gain)

```python
def dcg(scores: list[float], k: int) -> float:
    """Discounted cumulative gain."""
    return sum(score / np.log2(i + 2) for i, score in enumerate(scores[:k]))

def ndcg(retrieved: list[str], golden_set: set[str], k: int) -> float:
    """Normalized DCG."""
    # Binary relevance
    relevance = [1.0 if doc in golden_set else 0.0 for doc in retrieved[:k]]
    
    # DCG
    dcg_score = dcg(relevance, k)
    
    # Ideal DCG
    ideal_relevance = sorted(relevance, reverse=True)
    idcg = dcg(ideal_relevance, k)
    
    return dcg_score / idcg if idcg > 0 else 0.0
```

## Testing Abstention

### Unit Test

```python
def test_abstention_low_relevance():
    # Simulate low relevance scores
    dense_results = [ScoredChunk(score=0.1)]  # Below threshold 0.2
    sparse_results = [ScoredChunk(score=3.0)] # Below threshold 8.0
    
    best_dense = max(r.score for r in dense_results)
    best_sparse = max(r.score for r in sparse_results)
    
    # Should abstain
    assert best_dense < 0.2
    assert best_sparse < 8.0
```

### Integration Test

```python
async def test_abstention_on_unknown_topic():
    # Query about something not in index
    query = "What is the capital of Jupiter?"
    
    answer = await rag_service.answer(query, principal=...)
    
    # Should abstain (not hallucinate)
    assert "couldn't find information" in answer.answer.lower()
    assert not answer.grounded  # Not grounded in documents
```

## Performance Impact

| Scenario | Latency | Cost |
|----------|---------|------|
| Abstention | Low | $ (no LLM call) |
| No abstention | Medium | $$ (LLM call) |

**Savings**: Abstention saves LLM tokens and latency when no relevant context exists.

## Best Practices

### 1. Monitor Abstention Rate

```python
# Log abstention rate
abstention_count = 0
total_queries = 0

async def handle_query(query):
    global abstention_count, total_queries
    total_queries += 1
    
    answer = await rag_service.answer(query, ...)
    
    if "couldn't find" in answer.answer:
        abstention_count += 1
    
    if total_queries % 1000 == 0:
        rate = abstention_count / total_queries
        print(f"Abstention rate: {rate:.1%}")
```

**Target**: <10% abstention rate for well-indexed content.

### 2. Adjust Thresholds Based on Use Case

```python
# High precision (few false positives)
abstain_min_dense: float = 0.4  # More strict
abstain_min_sparse: float = 12.0

# High recall (few false negatives)
abstain_min_dense: float = 0.1  # More lenient
abstain_min_sparse: float = 4.0
```

### 3. Provide Helpful Messages

```python
# Generic
"couldn't find information about this in the knowledge base"

# Specific
f"I couldn't find information about '{query}' in the indexed documents. " \
f"Try rephrasing your question or check that the relevant documents have been indexed."
```

### 4. Combine with Query Rewrite

```python
# If abstention, suggest rephrasing
if "couldn't find" in answer.answer:
    # Suggest query variants
    suggestions = generate_suggestions(query)
    answer.suggestions = suggestions
```

## Summary

| Threshold | Value | Purpose |
|-----------|-------|---------|
| dense | 0.2 | Cosine similarity (Gemini) |
| sparse | 8.0 | BM25 score |
| abstention rate | <10% | Performance target |

### Abstention Flow

```
Retrieval results
    ↓
Check best dense score >= 0.2?
    ↓ YES
Check best sparse score >= 8.0?
    ↓ YES (at least one)
Proceed to LLM
    ↓ NO (neither)
Return "couldn't find" message
```

**Pro Tip**: Start with default thresholds, then tune using your eval set. Monitor abstention rate in production to detect index coverage issues.