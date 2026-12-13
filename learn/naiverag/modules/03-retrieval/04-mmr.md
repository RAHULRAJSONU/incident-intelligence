# Maximal Marginal Relevance (MMR)

## Overview

MMR is a diversity algorithm that balances relevance and variety in search results. NaiveRAG uses MMR to avoid returning near-duplicate chunks.

## 🧪 Practical Lab: MMR Diversity

### Mini-Project: Implement MMR Step-by-Step

**Goal**: Build MMR selection logic manually.

**Formula**:
```
MMR Score = λ × Relevance - (1 - λ) × Similarity_to_Selected
```

**Steps**:

1. Start with 5 candidates ranked by relevance (e.g., scores 0.85, 0.82, 0.80, 0.78, 0.75)
2. Set `λ=0.7` (70% relevance, 30% diversity)
3. Pick most relevant first
4. For remaining, calculate MMR score vs already-selected
5. Pick highest MMR, repeat until `top_k=3`

**Test**: Verify diversity (similar items should be excluded).

---

### Exercise 1: Lambda Tuning

**Goal**: See how `λ` affects results.

**Try**:
| λ | Effect |
|---|--------|
| 1.0 | Pure relevance (no diversity) |
| 0.7 | Balanced (default) |
| 0.5 | Moderate diversity |
| 0.2 | High diversity |

**Task**: With `λ=0.9`, does MMR behave like no MMR? With `λ=0.3`, do you get too much variety?

---

### Exercise 2: MMR vs No MMR

**Goal**: Compare top-3 results with and without MMR.

**Test**: 
- Without MMR: `["Password recovery", "Password reset", "Account reset"]` (similar)
- With MMR: `["Password recovery", "Account reset", "Login change"]` (different)

**Question**: Which is better for user experience?

---

### Debugging Tips

- **Ranking order**: Ensure candidates are pre-sorted by relevance
- **Similarity matrix**: Verify cosine similarity is symmetric
- **Edge case**: If all candidates are identical, MMR should still pick top-k
- **Performance**: For n > 100, use early exit or approximate similarity

---

## When MMR Fails (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Too similar results | λ too high | Decrease to 0.5 or 0.3 |
| Too diverse results | λ too low | Increase to 0.8 or 0.9 |
| Performance slow | n too large | Reduce candidates before MMR (top 20) |

---

## Bonus Challenge: Hybrid Diversity

**Goal**: Combine MMR with keyword diversity.

**Idea**: penalize similarity only if same topic (e.g., same heading in markdown).

**Try**: Modify MMR to skip penalty if `chunk.metadata.section != selected.metadata.section`

---

## Implementation in NaiveRAG

```python
def mmr(
    candidates: list[ScoredChunk],
    vectors: np.ndarray | None,
    query_vec: np.ndarray,
    top_k: int,
    lam: float,
) -> list[ScoredChunk]:
    """Maximal Marginal Relevance: trade relevance for diversity."""
    
    # Early exit conditions
    if vectors is None or lam >= 1.0 or len(candidates) <= top_k:
        return candidates[:top_k]
    
    # Relevance scores (normalize to [0, 1])
    rel = np.array([c.score for c in candidates], dtype=np.float32)
    rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    
    # Similarity matrix (cosine similarity between candidates)
    sim = vectors @ vectors.T
    
    selected = []
    remaining = list(range(len(candidates)))
    
    while remaining and len(selected) < top_k:
        if not selected:
            # First selection: pick most relevant
            best_idx = remaining[int(np.argmax(rel[remaining]))]
        else:
            # Calculate MMR scores
            red = sim[np.ix_(remaining, selected)].max(axis=1)  # Max similarity to selected
            scores = lam * rel[remaining] - (1 - lam) * red
            
            best_idx = remaining[int(np.argmax(scores))]
        
        selected.append(best_idx)
        remaining.remove(best_idx)
    
    return [candidates[i] for i in selected]
```

## The Problem

Dense search returns similar results:

```
Query: "How do I reset my password?"

Search Results:
1. "Password recovery procedure" (0.85)
2. "Password reset steps" (0.82)
3. "Account access reset" (0.80)
4. "How to change login credentials" (0.78)
5. "Password recovery guide" (0.75)
```

**Problem**: All results are semantically similar. User sees redundant information.

## MMR Solution

MMR trades off relevance for diversity:

```python
MMR Score = λ × Relevance - (1 - λ) × Similarity_to_selected

where:
- λ (lambda): Diversity-relevance tradeoff (0.0-1.0)
- Relevance: Score from retrieval
- Similarity: Cosine similarity to already-selected results
```

### Example

```python
# Parameters
lambda = 0.7  # 70% relevance, 30% diversity
top_k = 3

# Initial candidates
candidates = [
    Chunk("Password recovery procedure", score=0.85),
    Chunk("Password reset steps", score=0.82),
    Chunk("Account access reset", score=0.80),
    Chunk("How to change login credentials", score=0.78),
    Chunk("Password recovery guide", score=0.75),
]

# Step 1: Pick most relevant
selected = [Chunk("Password recovery procedure", score=0.85)]
remaining = [other 4 chunks]

# Step 2: Calculate MMR scores for remaining
for c in remaining:
    similarity = cosine_similarity(selected[0].embedding, c.embedding)
    mmr_score = 0.7 * c.score - 0.3 * similarity
    
    # Results:
    # "Password reset steps": 0.7×0.82 - 0.3×0.9 = 0.27
    # "Account access reset": 0.7×0.80 - 0.3×0.85 = 0.305
    # "How to change login": 0.7×0.78 - 0.3×0.88 = 0.258
    # "Password recovery guide": 0.7×0.75 - 0.3×0.92 = 0.219

# Pick highest MMR score
selected = [
    Chunk("Password recovery procedure", score=0.85),
    Chunk("Account access reset", score=0.80),  # More diverse!
]
remaining = [3 chunks]

# Step 3: Repeat
# Calculate MMR with 2 selected chunks
# Pick best from remaining

# Final result (top 3)
[
    Chunk("Password recovery procedure", score=0.85),
    Chunk("Account access reset", score=0.80),
    Chunk("How to change login credentials", score=0.78),  # Even more diverse!
]
```

## Implementation in NaiveRAG

```python
def mmr(
    candidates: list[ScoredChunk],
    vectors: np.ndarray | None,
    query_vec: np.ndarray,
    top_k: int,
    lam: float,
) -> list[ScoredChunk]:
    """Maximal Marginal Relevance: trade relevance for diversity."""
    
    # Early exit conditions
    if vectors is None or lam >= 1.0 or len(candidates) <= top_k:
        return candidates[:top_k]
    
    # Relevance scores (normalize to [0, 1])
    rel = np.array([c.score for c in candidates], dtype=np.float32)
    rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    
    # Similarity matrix (cosine similarity between candidates)
    sim = vectors @ vectors.T
    
    selected = []
    remaining = list(range(len(candidates)))
    
    while remaining and len(selected) < top_k:
        if not selected:
            # First selection: pick most relevant
            best_idx = remaining[int(np.argmax(rel[remaining]))]
        else:
            # Calculate MMR scores
            red = sim[np.ix_(remaining, selected)].max(axis=1)  # Max similarity to selected
            scores = lam * rel[remaining] - (1 - lam) * red
            
            best_idx = remaining[int(np.argmax(scores))]
        
        selected.append(best_idx)
        remaining.remove(best_idx)
    
    return [candidates[i] for i in selected]
```

### Step-by-Step

1. **Normalize relevance**: `rel = (score - min) / (max - min)`
2. **Compute similarity matrix**: `sim = V @ V.T` (cosine similarity)
3. **Select first item**: Most relevant (`argmax(rel)`)
4. **Iteratively select**:
   - Calculate MMR score: `λ × rel - (1-λ) × max(sim to selected)`
   - Pick item with highest MMR score
   - Add to selected, remove from remaining
5. **Return top-k**

## Lambda (λ) Parameter

### Values and Effects

| λ | Behavior | Use Case |
|---|----------|----------|
| 1.0 | Pure relevance (no diversity) | Single correct answer |
| 0.7 | Balanced (default) | Most use cases |
| 0.5 | Moderate diversity | Multiple valid answers |
| 0.2 | High diversity | Exploration, variety |

### Default: 0.7

```python
# rag/config.py
mmr_lambda: float = 0.7  # RAG_MMR_LAMBDA
```

## Integration with Retrieval Pipeline

```python
async def retrieve(self, query: str, principal: Principal, ...):
    # 1. Hybrid retrieval (dense + sparse → RRF)
    candidates = await self.retriever.retrieve(plan, flt)
    
    # 2. Rerank (optional)
    ranked = await self.reranker.rerank(plan.standalone, 
                                        candidates[:20],  # top 20
                                        self.s.rerank_top_n)
    
    # 3. MMR for diversity
    vecs = self.index.vectors.vectors_for([c.chunk.chunk_id for c in ranked])
    qvec = self.index.embedder.embed_query(plan.standalone)
    ranked = mmr(ranked, vecs, qvec, k=self.s.final_top_k, 
                 lam=self.s.mmr_lambda)
    
    return ranked
```

## When to Use MMR

### Enable MMR (λ < 1.0)

- ✅ General knowledge search
- ✅ Multiple valid answers
- ✅ Content with similar sections
- ✅ User needs variety

### Disable MMR (λ = 1.0)

- ❌ Exact answer needed (e.g., "What is the API endpoint?")
- ❌ Single correct answer
- ❌ Code search (precision over variety)
- ❌When retrieval is already diverse

## Performance

| Operation | Complexity | Notes |
|-----------|------------|-------|
| MMR | O(n²) | n = number of candidates |
| Vector similarity | O(n×d) | d = embedding dimension |
| Total | O(n² + n×d) | Manageable for n < 100 |

### Optimization: Early Exit

```python
# If already ≤ top_k candidates, skip MMR
if len(candidates) <= top_k:
    return candidates
```

### Optimization: Sparse Similarity

For very large candidate sets:

```python
# Only compute similarity to top candidates
top_n = min(100, len(candidates))
sim = vectors[:top_n] @ vectors[:top_n].T
```

## Configuration

```python
# rag/config.py
mmr_lambda: float = 0.7       # RAG_MMR_LAMBDA
final_top_k: int = 8          # RAG_FINAL_TOP_K
```

## Comparison with Other Diversity Methods

### 1. Simple Deduplication

```python
# Remove near-duplicates by threshold
if cosine_similarity(a, b) > 0.9:
    remove b
```

**Problem**: May remove valid alternatives.

### 2. RRF (Already Covered)

RRF boosts documents appearing in multiple lists, but doesn't actively diversify.

### 3. MMR (Active Diversification)

MMR explicitly trades relevance for diversity at selection time.

### 4. Binning

```python
# Group by topic, pick from each bin
bins = group_by_topic(candidates)
return [pick_top(bin) for bin in bins]
```

**Problem**: Requires topic classification.

## Testing

### Unit Test

```python
def test_mmr_diversity():
    # Create candidates with high similarity
    candidates = [
        ScoredChunk(chunk=Chunk(chunk_id=f"doc{i}"), score=1.0-i*0.1)
        for i in range(5)
    ]
    
    # Embeddings with high similarity
    vectors = np.array([
        [1.0, 0.0, 0.0],  # doc0
        [0.95, 0.1, 0.0], # doc1
        [0.9, 0.2, 0.0],  # doc2
        [0.85, 0.3, 0.0], # doc3
        [0.8, 0.4, 0.0],  # doc4
    ])
    
    # Run MMR
    result = mmr(candidates, vectors, np.array([1.0, 0.0, 0.0]), 
                 top_k=3, lam=0.7)
    
    # Verify diversity (similarity between selected should be < 0.9)
    for i, c1 in enumerate(result):
        for c2 in result[i+1:]:
            sim = cosine_similarity(
                vectors[int(c1.chunk.chunk_id[-1])],
                vectors[int(c2.chunk.chunk_id[-1])]
            )
            assert sim < 0.9
```

## Advanced Variants

### 1. Context-Aware MMR

```python
# Penalize similarity only within same category
if chunk.metadata.get("category") == selected.category:
    similarity_penalty = 0.3
else:
    similarity_penalty = 0.0

mmr_score = lam * rel - (1-lam) * (sim + similarity_penalty)
```

### 2. Query-Adaptive Lambda

```python
# Higher lambda for ambiguous queries
if len(query.split()) < 3:
    lam = 0.9  # Focus on relevance
else:
    lam = 0.7  # Standard diversity
```

### 3. Multi-Query MMR

```python
# Run MMR separately for each query variant
results = []
for variant in query_variants:
    variant_results = mmr(candidates[variant], ...)
    results.extend(variant_results)

# Apply MMR again on combined results
final = mmr(results, ..., lam=0.8)
```

## Best Practices

### 1. Tune Lambda

```bash
# Start with default
mmr_lambda = 0.7

# If results too similar → decrease lambda
mmr_lambda = 0.5

# If results too diverse → increase lambda
mmr_lambda = 0.85
```

### 2. Use with Reranking

```python
# 1. Rerank (LLM or cross-encoder)
reranked = rerank(query, candidates[:20])

# 2. MMR on reranked
final = mmr(reranked, vectors, query_vec, top_k=8, lam=0.7)
```

### 3. Combine with Abstention

```python
# Don't return results if no relevant matches
best_score = max(c.score for c in candidates)
if best_score < threshold:
    return []  # Abstain
```

## Summary

| Method | Approach | When to Use |
|--------|----------|-------------|
| No MMR (λ=1) | Pure relevance | Single answer |
| MMR (λ=0.7) | Relevance + diversity | General search |
| Low λ (0.3) | High diversity | Exploration |

**Pro Tip**: MMR is most valuable when your content has redundancy (e.g., similar sections in documentation). For highly unique content, it may not help.

### MMR Flow

```
Candidates (from RRF)
    ↓
Normalize relevance scores
    ↓
Compute similarity matrix
    ↓
Select first (most relevant)
    ↓
Iteratively select:
    - Calculate MMR = λ×rel - (1-λ)×sim_to_selected
    - Pick highest MMR
    - Add to selected
    ↓
Return top-k diverse results
```