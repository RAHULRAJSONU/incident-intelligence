# Retrieval Modules

This folder contains detailed guides for the retrieval pipeline components.

## Modules

### 01 - Dense vs Sparse Search
- Vector search (semantic similarity)
- BM25 (keyword matching)
- Comparison and use cases
- When to use each

### 02 - Query Transformations
- History condensation
- Multi-query paraphrasing
- HyDE (Hypothetical Document Embeddings)
- Query planning

### 03 - Reciprocal Rank Fusion (RRF)
- Combining multiple retrievers
- Formula and implementation
- Weighted RRF
- Performance optimization

### 04 - Maximal Marginal Relevance (MMR)
- Balancing relevance and diversity
- Lambda parameter tuning
- Implementation details
- Comparison with alternatives

### 05 - Abstention
- Relevance gate
- Threshold tuning (dense/sparse)
- Performance metrics (Hit@K, Recall@K, MRR, nDCG)
- Testing and best practices

## Learning Path

1. Start with **Dense vs Sparse Search** to understand individual retrievers
2. Learn **Query Transformations** for improving query quality
3. Study **RRF** for merging retriever results
4. Master **MMR** for result diversity
5. Understand **Abstention** for safety and quality

## Key Concepts

| Concept | Purpose |
|---------|---------|
| Dense Search | Semantic similarity using embeddings |
| Sparse Search | Keyword matching with BM25 |
| Multi-Query | Generate query variants for better coverage |
| RRF | Merge results from multiple retrievers |
| MMR | Balance relevance and diversity |
| Abstention | Refrain from answering when no relevant context |

## Best Practices

- **Hybrid search**: Use both dense and sparse for best results
- **Query variants**: 3-5 paraphrases typically optimal
- **Lambda**: 0.7 is good default for MMR diversity
- **Thresholds**: Tune dense/sparse thresholds for your data