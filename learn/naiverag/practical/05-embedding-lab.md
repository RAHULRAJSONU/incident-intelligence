# Practical Lab 4: Embeddings & Retrieval

> **Goal**: Compare embedding models, understand cosine similarity, and build a basic retriever.

---

## Step 0: Install

```bash
pip install sentence-transformers numpy
```

---

## Step 1: Simple Embedding Demo

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The cat sat on the mat.",
    "A dog ran in the park.",
    "Machine learning is awesome.",
]

embeddings = model.encode(sentences)
print(f"Shape: {embeddings.shape}")  # (3, 384)

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("\nSimilarities:")
print(f"cat vs dog:   {cosine_sim(embeddings[0], embeddings[1]):.3f}")
print(f"cat vs ML:    {cosine_sim(embeddings[0], embeddings[2]):.3f}")
print(f"dog vs ML:    {cosine_sim(embeddings[1], embeddings[2]):.3f}")
```

**Observation**:
- Which pair is most similar? Why?

---

## Step 2: Build a Tiny Retriever

```python
from collections import defaultdict

docs = [
    "30-day money-back guarantee.",
    "Free shipping over $50.",
    "Contact support@example.com",
]

# Index
doc_emb = {d: model.encode(d) for d in docs}

def search(query, top_k=2):
    q_emb = model.encode(query)
    scores = []
    for doc, emb in doc_emb.items():
        score = cosine_sim(q_emb, emb)
        scores.append((doc, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]

# Test
results = search("What is your refund policy?")
print("\nSearch: 'refund policy'")
for doc, score in results:
    print(f"  [{score:.3f}] {doc}")
```

---

## Step 3: Dense vs Sparse Search (BM25)

```python
from rank_bm25 import BM25Okapi

# Tokenize docs
tokenized_docs = [d.lower().split() for d in docs]
bm25 = BM25Okapi(tokenized_docs)

def bm25_search(query, top_k=2):
    q_tokens = query.lower().split()
    scores = bm25.get_scores(q_tokens)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]

# Compare
query = "free shipping"
print("\nDense search:")
for doc, score in search(query):
    print(f"  [{score:.3f}] {doc}")

print("\nSparse (BM25):")
for doc, score in bm25_search(query):
    print(f"  [{score:.3f}] {doc}")
```

**Observation**:
- Which method finds "shipping" better? Why?

---

## Step 4: RRF (Reciprocal Rank Fusion)

```python
def rrf(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for i, item in enumerate(ranking):
            doc, score = item
            scores[doc] += 1 / (k + i + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

dense_ranking = search("shipping")
sparse_ranking = bm25_search("shipping")

rrf_results = rrf([dense_ranking, sparse_ranking])
print("\nRRF fused:")
for doc, score in rrf_results:
    print(f"  [{score:.3f}] {doc}")
```

**Observation**:
- Did RRF improve recall?

---

## Try This Exercises

1. **Model comparison**: Try `all-MiniLM-L6-v2` vs `all-mpnet-base-v2`. How do scores differ?

2. **Hybrid weights**: Try `0.8 * dense + 0.2 * sparse`. What changes?

3. **Cache impact**: Time 100 queries with and without caching embeddings.

4. **Dimensionality**: Try reducing embeddings with PCA. Does it hurt?

5. **Real docs**: Embed 10 real policy docs. Which chunks match "cancellation"?

---

## Next

Go to `../modules/03-retrieval/` for NaiveRAG’s full retrieval pipeline.
