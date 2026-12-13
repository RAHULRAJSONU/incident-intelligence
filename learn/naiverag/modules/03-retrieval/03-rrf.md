# Reciprocal Rank Fusion (RRF)

## Overview

RRF is a meta-ranking algorithm that combines results from multiple retrievers into a single ranked list. NaiveRAG uses RRF to merge dense and sparse search results.

## 🧪 Practical Lab: RRF & Retrieval Fusion

### Mini-Project: Implement RRF from Scratch

**Goal**: Build RRF fusion logic step-by-step.

**Formula**:
```
RRF_score(doc) = Σ weight / (k + rank_i)
```
where `k=60` (constant), `rank_i` is the rank in retriever `i`.

**Steps**:

1. Get dense ranking: `[doc1, doc3, doc2, ...]`
2. Get sparse ranking: `[doc3, doc1, doc4, ...]`
3. For each doc, sum `1 / (60 + rank)` from both lists
4. Sort by fused score

**Test**:
```python
dense = [("doc1", 0.9), ("doc3", 0.8), ("doc2", 0.7)]
sparse = [("doc3", 15.2), ("doc1", 12.1), ("doc4", 8.5)]

fused = rrf([dense, sparse])
assert fused[0][0] == "doc3"  # Rank 2 in dense + rank 1 in sparse
```

---

### Exercise 1: k Value Experiment

**Goal**: Understand how `k` affects fusion.

**Try**: Test with `k=10`, `k=60`, `k=100`.

| k | Effect |
|---|--------|
| 10 | Early ranks dominate (sparse heavily weighted) |
| 60 | Balanced (default) |
| 100 | Later ranks matter more |

**Test**: With `k=10`, does rank 1 sparse dominate even if dense rank is poor?

---

### Exercise 2: Three Retriever Fusion

**Goal**: Add a third retriever (e.g., BM25 with boosted keywords).

**Try**: Fuse 3 lists:
1. Dense (all queries)
2. Sparse (original query)
3. Sparse (keyword-boosted)

**Formula extension**: `RRF_score = 1/(k+r1) + 1/(k+r2) + 1/(k+r3)`

---

### Debugging Tips

- **Empty results**: Check if any retriever returned results
- **Same scores**: Verify ranks start at 1 (not 0)
- **Performance**: Use dicts `{doc_id: score}` instead of nested loops

---

## When RRF Fails (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| One retriever dominates | Score scales differ | Normalize before RRF |
| Low recall | `k` too high | Decrease `k` to 30 |
| High redundancy | Both retrievers find same docs | Add MMR after RRF |

---

## Bonus Challenge: Build a Hybrid Retriever

**Goal**: Combine dense + sparse + RRF into one retriever.

**Steps**:
1. Index 10 documents
2. Implement dense search (embeddings)
3. Implement sparse search (BM25)
4. Fuse with RRF
5. Test on 5 queries

**Metrics**: Recall@5 = % of relevant docs in top 5.

---

## Implementation in NaiveRAG

```python
def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, float, list[ScoredChunk]]], 
    k: int = 60
) -> list[ScoredChunk]:
    """ranked_lists: [(name, weight, results)]."""
    
    # Accumulate scores
    fused: dict[str, float] = defaultdict(float)
    best: dict[str, ScoredChunk] = {}
    per_stage: dict[str, dict[str, float]] = defaultdict(dict)
    
    for name, weight, results in ranked_lists:
        for rank, sc in enumerate(results, start=1):
            cid = sc.chunk.chunk_id
            fused[cid] += weight / (k + rank)
            best.setdefault(cid, sc)
            prev = per_stage[cid].get(name)
            per_stage[cid][name] = max(prev, sc.score) if prev is not None else sc.score
    
    # Create final list
    out = [
        ScoredChunk(
            chunk=best[cid].chunk, 
            score=s, 
            scores={**per_stage[cid], "rrf": s}
        )
        for cid, s in fused.items()
    ]
    
    # Sort by RRF score
    out.sort(key=lambda x: -x.score)
    
    # Normalize to [0, 1]
    if out:
        top = out[0].score
        for sc in out:
            sc.score = sc.score / top
    
    return out
```

## The Problem

Dense and sparse search return different rankings:

```
Dense Search (semantic):
1. "Password recovery procedure" (0.85)
2. "Account access reset" (0.82)
3. "How to change password?" (0.78)

Sparse Search (keyword):
1. "Reset your password at example.com" (2.8)
2. "Password reset form" (2.5)
3. "Password recovery procedure" (1.2)
```

**Challenge**: How to combine these rankings?

---

## RRF Algorithm

### Core Idea

For each document, compute a score based on its rank in each list:

```
RRF(score) = Σ weight / (k + rank)

where:
- weight: retriever-specific weight
- k: smoothing constant (default: 60)
- rank: position in list (1-indexed)
```

### Example Calculation

```python
# Parameters
k = 60
dense_weight = 1.0
sparse_weight = 1.0

# Results
dense_results = [
    ("doc1", 0.85),  # "Password recovery"
    ("doc2", 0.82),  # "Account reset"
    ("doc3", 0.78),  # "Change password"
]

sparse_results = [
    ("doc4", 2.8),   # "Reset password page"
    ("doc1", 1.2),   # "Password recovery" (appears in BOTH!)
    ("doc5", 0.9),   # "Password help"
]

# Compute RRF scores
scores = defaultdict(float)

for rank, (doc_id, _) in enumerate(dense_results, start=1):
    scores[doc_id] += dense_weight / (k + rank)

for rank, (doc_id, _) in enumerate(sparse_results, start=1):
    scores[doc_id] += sparse_weight / (k + rank)

# Final scores
{
    "doc1": 1.0/61 + 1.0/62 = 0.0328,  # Appears in both!
    "doc2": 1.0/62 = 0.0161,           # Dense only
    "doc3": 1.0/63 = 0.0159,           # Dense only
    "doc4": 1.0/61 = 0.0164,           # Sparse only
    "doc5": 1.0/63 = 0.0159,           # Sparse only
}

# Rank by RRF score
1. "doc1" (0.0328) ← Appears in BOTH lists!
2. "doc4" (0.0164)
3. "doc2" (0.0161)
4. "doc3" (0.0159)
5. "doc5" (0.0159)
```

### Why RRF Works

1. **Rank-based**: Ignores raw scores (differing scales)
2. **Rank penalty**: Higher ranks (lower numbers) get more weight
3. **Smoothed**: k prevents division by zero
4. **Combination**: Documents appearing in multiple lists get boosted

### Formula Properties

| Property | Behavior |
|----------|----------|
| **Rank 1** | Score = weight / (k + 1) |
| **Rank 10** | Score = weight / (k + 10) |
| **Rank 60** | Score = weight / (k + 60) = weight / 120 |
| **Rank ∞** | Score → 0 |

---

## Implementation in NaiveRAG

```python
def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, float, list[ScoredChunk]]], 
    k: int = 60
) -> list[ScoredChunk]:
    """ranked_lists: [(name, weight, results)]."""
    
    # Accumulate scores
    fused: dict[str, float] = defaultdict(float)
    best: dict[str, ScoredChunk] = {}
    per_stage: dict[str, dict[str, float]] = defaultdict(dict)
    
    for name, weight, results in ranked_lists:
        for rank, sc in enumerate(results, start=1):
            cid = sc.chunk.chunk_id
            fused[cid] += weight / (k + rank)
            best.setdefault(cid, sc)
            prev = per_stage[cid].get(name)
            per_stage[cid][name] = max(prev, sc.score) if prev is not None else sc.score
    
    # Create final list
    out = [
        ScoredChunk(
            chunk=best[cid].chunk, 
            score=s, 
            scores={**per_stage[cid], "rrf": s}
        )
        for cid, s in fused.items()
    ]
    
    # Sort by RRF score
    out.sort(key=lambda x: -x.score)
    
    # Normalize to [0, 1]
    if out:
        top = out[0].score
        for sc in out:
            sc.score = sc.score / top
    
    return out
```

### Input Format

```python
ranked_lists = [
    ("dense_0", 1.0, [ScoredChunk(...), ...]),
    ("dense_1", 0.6, [ScoredChunk(...), ...]),
    ("sparse", 1.0, [ScoredChunk(...), ...]),
]
```

### Output Format

```python
[
    ScoredChunk(
        chunk=Chunk(...),
        score=0.0328,      # RRF score (normalized)
        scores={
            "dense_0": 0.85,  # Original dense score
            "dense_1": 0.72,
            "sparse": 1.2,    # Original sparse score
            "rrf": 0.0328     # Final RRF score
        }
    ),
    ...
]
```

---

## Weighted RRF

### Different Weights for Different Retrievers

```python
# Dense variants get different weights
tasks = [
    ("dense_0", 1.0, dense_results_0),      # Original query (highest weight)
    ("dense_1", 0.6, dense_results_1),      # Paraphrase 1
    ("dense_2", 0.6, dense_results_2),      # Paraphrase 2
    ("hyde", 0.6, hyde_results),            # HyDE passage
    ("sparse", 1.0, sparse_results),        # BM25
]
```

### Why Weight Differently?

- **Original query** (rank 0): Higher weight (1.0)
- **Paraphrases** (rank 1+): Lower weight (0.6) - slightly lower confidence
- **HyDE**: Lower weight (0.6) - hypothetical, not direct query

---

## RRF vs Other Fusion Methods

### 1. Simple Score Aggregation

```python
# Average scores
score = (dense_score + sparse_score) / 2
```

**Problem**: Scores are on different scales!

### 2. Normalized Score Aggregation

```python
# Normalize scores to [0, 1] then average
dense_norm = (dense_score - min_dense) / (max_dense - min_dense)
sparse_norm = (sparse_score - min_sparse) / (max_sparse - min_sparse)
score = (dense_norm + sparse_norm) / 2
```

**Better**, but still loses rank information.

### 3. RRF (NaiveRAG's Choice)

```python
# Rank-based fusion
score = dense_weight / (k + dense_rank) + sparse_weight / (k + sparse_rank)
```

**Advantages**:
- ✅ Rank-based (scale-invariant)
- ✅ Boosts documents appearing in multiple lists
- ✅ Smoothed (no division by zero)
- ✅ Proven effective in IR literature

---

## Parameters

### k (Smoothing Constant)

```python
k: int = 60  # RAG_RRF_K
```

**Effect**:

| k | Behavior |
|---|----------|
| 10 | Strict rank penalty (top 10 matter a lot) |
| 60 | Balanced (default) |
| 100 | Gentle penalty (more uniform scores) |

**Rule of thumb**: k ≈ 2× top_k

### Normalization

RRF scores are normalized to [0, 1]:

```python
if out:
    top = out[0].score
    for sc in out:
        sc.score = sc.score / top
```

**Why**: Allows consistent relevance thresholds across queries.

---

## Relevance Thresholds

### Abstention Gate

```python
# RRF scores are rank-based, so they cannot tell
# "best of a bad bunch" from a real match; raw retriever scores can.

best_dense = max((r[0].score for n, _, r in lists if n.startswith("dense") and r), 
                 default=None)
best_sparse = max((r[0].score for n, _, r in lists if n == "sparse" and r), 
                  default=None)

dense_ok = best_dense is not None and best_dense >= self.s.abstain_min_dense
sparse_ok = best_sparse is not None and best_sparse >= self.s.abstain_min_sparse

if not (dense_ok or sparse_ok):
    return []  # Abstain!
```

### Threshold Values

```python
# rag/config.py
abstain_min_dense: float = 0.2   # Dense cosine similarity
abstain_min_sparse: float = 8.0  # BM25 score
```

**Note**: Sparse threshold is higher because BM25 scores are larger.

---

## Performance

| Operation | Complexity | Notes |
|-----------|------------|-------|
| RRF fusion | O(n) | n = total results |
| Normalization | O(n) | Single pass |
| Total | O(n) | Fast |

**Optimization**: Use efficient dict operations (Python defaultdict).

---

## Testing

### Unit Test

```python
def test_reciprocal_rank_fusion():
    # Create test results
    results1 = [
        ScoredChunk(chunk=Chunk(chunk_id="doc1"), score=0.8),
        ScoredChunk(chunk=Chunk(chunk_id="doc2"), score=0.7),
    ]
    results2 = [
        ScoredChunk(chunk=Chunk(chunk_id="doc3"), score=2.5),
        ScoredChunk(chunk=Chunk(chunk_id="doc1"), score=1.2),  # Overlap!
    ]
    
    # Run RRF
    fused = reciprocal_rank_fusion([
        ("dense", 1.0, results1),
        ("sparse", 1.0, results2),
    ], k=60)
    
    # Verify doc1 appears at top (in both lists)
    assert fused[0].chunk.chunk_id == "doc1"
    
    # Verify scores are normalized
    assert 0 <= fused[0].score <= 1
    assert fused[0].score == 1.0  # Top score normalized to 1.0
```

---

## Advanced Variants

### 1. BM25-Style RRF

```python
# Weight by inverse document frequency
weight = IDF(term)
score = IDF(term) / (k + rank)
```

### 2. Tunable RRF

```python
# Learn weights from data
weights = {"dense": 0.7, "sparse": 0.3}
score = weights["dense"] * (1 / (k + dense_rank)) + \
        weights["sparse"] * (1 / (k + sparse_rank))
```

### 3. Context-Aware RRF

```python
# Boost scores based on metadata match
if chunk.metadata.get("department") == query_department:
    score *= 1.2  # 20% boost
```

---

## Summary

| Fusion Method | Pros | Cons | Best For |
|---------------|------|------|----------|
| Simple Average | Simple | Scale issues | Similar scales |
| Normalized Avg | Handles different scales | Loses rank info | General |
| **RRF** | **Rank-based, boosts overlaps** | **Complex** | **Hybrid search** |

**Pro Tip**: RRF is the gold standard for hybrid retrieval. It's simple, effective, and proven in information retrieval research.

### When RRF shines:

1. **Multiple retrievers** (dense + sparse)
2. **Query variants** (multi-query, HyDE)
3. **Need robust ranking** (production systems)

### When to consider alternatives:

1. **Single retriever** (no fusion needed)
2. **Real-time constraints** (RRF may be overkill)
3. **Specialized scoring** (domain-specific weights)