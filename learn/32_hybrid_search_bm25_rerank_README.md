# Hybrid Search: BM25 + Learning-to-Rank

## Overview

This module demonstrates a hybrid search architecture combining:

- **BM25**: Fast lexical retrieval using keyword matching
- **Vector Search**: Semantic retrieval using embeddings
- **Learning-to-Rank (LTR)**: Optimally combines retrieval signals

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      QUERY                                   │
└────────────────────┬────────────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
    ┌────▼────┐           ┌────▼────┐
    │  BM25   │           │ Vector  │
    │ Lexical │           │ Semantic│
    └────┬────┘           └────┬────┘
         │                       │
         └───────────┬───────────┘
                     │
              ┌──────▼──────┐
              │  Merge &    │
              │  Deduplicate│
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  LTR        │
              │  Reranker   │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  Top-k      │
              │  Results    │
              └─────────────┘
```

## Components

### 1. BM25Store (`src/retrieval/bm25_store.py`)

In-memory BM25 index for fast lexical search:

```python
from incident_intelligence.retrieval.bm25_store import BM25Store

bm25 = BM25Store()
bm25.add_documents(docs)
results = bm25.search("query", k=10)
```

### 2. LearningToRankReranker (`src/reranking/learning_to_rank.py`)

Combines multiple signals with learned weights:

- BM25 score (lexical relevance)
- Semantic score (vector similarity)
- Positional features (rank position)
- Length normalization (shorter is often better)

```python
from incident_intelligence.reranking.learning_to_rank import LearningToRankReranker

reranker = LearningToRankReranker()
reranker.fit(training_data)  # Learn weights from feedback
reranked = reranker.rerank(query, candidates)
```

### 3. Hybrid Search (`learn/32_hybrid_search_bm25_rerank.py`)

Full demo with:

1. BM25 + vector retrieval
2. Candidate merging and deduplication
3. LTR reranking with learned weights
4. Comparison of individual vs hybrid methods

## Why Hybrid Search?

| Approach | Strengths | Weaknesses |
|----------|-----------|------------|
| BM25 | Fast, exact terms, acronyms | Synonyms, paraphrases fail |
| Vector | Semantic matching, synonyms | Slower, needs embeddings |
| Hybrid | Robust across query types | More complex |

## Training LTR Model

The LTR model learns from labeled training data:

```python
training_data = [
    {
        "query": "connection pool issues",
        "candidates": [
            {
                "content": "...",
                "bm25_score": 0.8,
                "semantic_score": 0.6,
                "relevance": 1  # 1= relevant, 0= not
            },
            # ... more candidates
        ]
    },
    # ... more queries
]
reranker.fit(training_data)
```

## Production Considerations

1. **Two-stage retrieval**: Use BM25 for coarse candidates, vector for refinement
2. **Caching**: Pre-compute embeddings; cache BM25 index
3. **Feedback loop**: Collect user clicks/ratings to retrain LTR model
4. **Distributed BM25**: For large corpora, use Elasticsearch/OpenSearch
5. **GPU reranking**: For large candidate sets, use transformer-based rerankers

## Running the Demo

```bash
uv run python learn/32_hybrid_search_bm25_rerank.py
```

## Files

- `src/retrieval/bm25_store.py` - BM25 lexical retrieval
- `src/reranking/learning_to_rank.py` - LTR reranker
- `learn/32_hybrid_search_bm25_rerank.py` - Full demo
- `learn/32_hybrid_search_bm25_rerank_README.md` - This file