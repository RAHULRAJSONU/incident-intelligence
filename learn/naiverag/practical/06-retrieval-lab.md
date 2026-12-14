# Practical Lab 5: Hybrid Retrieval (RRF, MMR, Abstention)

> **Goal**: Implement NaiveRAG’s retrieval features step by step.

---

## Step 0: Data Setup

```python
docs = [
    "Refund policy: 30-day money-back guarantee. Items must be unused.",
    "Shipping: Free over $50. 3-5 business days for domestic orders.",
    "International shipping: Available to 40+ countries.",
    "Contact: support@example.com or call 1-800-555-0199.",
    "Privacy: We never sell your data. See our policy for details.",
]
```

---

## Step 1: Dense Retrieval (Already Covered in Lab 4)

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
doc_emb = np.array([model.encode(d) for d in docs])
q_emb = model.encode("What is your refund policy?")

scores = doc_emb @ q_emb / (np.linalg.norm(doc_emb, axis=1) * np.linalg.norm(q_emb))
dense_ranking = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

print("Dense top-2:")
for d, s in dense_ranking[:2]:
    print(f"  [{s:.3f}] {d}")
```

---

## Step 2: Sparse Retrieval (BM25)

```python
from rank_bm25 import BM25Okapi

tokenized = [d.lower().split() for d in docs]
bm25 = BM25Okapi(tokenized)
bm25_scores = bm25.get_scores("refund policy".lower().split())
sparse_ranking = sorted(zip(docs, bm25_scores), key=lambda x: x[1], reverse=True)

print("\nSparse top-2:")
for d, s in sparse_ranking[:2]:
    print(f"  [{s:.3f}] {d}")
```

---

## Step 3: RRF Fusion

```python
def rrf(rankings, k=60):
    from collections import defaultdict
    scores = defaultdict(float)
    for ranking in rankings:
        for i, (doc, score) in enumerate(ranking):
            scores[doc] += 1 / (k + i + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

rrf_results = rrf([dense_ranking, sparse_ranking])
print("\nRRF fused top-2:")
for d, s in rrf_results[:2]:
    print(f"  [{s:.3f}] {d}")
```

---

## Step 4: MMR Diversity

```python
def mmr(query_emb, docs, doc_embs, lambda_param=0.7, top_k=2):
    q_norm = query_emb / np.linalg.norm(query_emb)
    doc_embs_norm = doc_embs / np.linalg.norm(doc_embs, axis=1, keepdims=True)
    
    selected = []
    selected_scores = []
    remaining = list(range(len(docs)))
    
    for _ in range(top_k):
        if not remaining:
            break
        
        # Relevance term
        relevance = doc_embs_norm[remaining] @ q_norm
        
        # Diversity term (max similarity to selected)
        if selected:
            sim_to_selected = doc_embs_norm[remaining] @ doc_embs_norm[selected].T
            max_sim = sim_to_selected.max(axis=1)
        else:
            max_sim = np.zeros(len(remaining))
        
        # MMR score
        mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim
        best_pos = int(np.argmax(mmr_score))
        best_idx = remaining[best_pos]
        selected.append(best_idx)
        selected_scores.append(float(mmr_score[best_pos]))
        remaining.remove(best_idx)
    
    return [(docs[i], score) for i, score in zip(selected, selected_scores)]

dense_emb = model.encode("refund policy")
doc_embs = np.array([model.encode(d) for d in docs])

mmr_results = mmr(dense_emb, docs, doc_embs, lambda_param=0.7)
print("\nMMR (λ=0.7) top-2:")
for d, _ in mmr_results:
    print(f"  {d}")
```

**Observation**:
- Does MMR avoid duplicate concepts?

---

## Step 5: Abstention (Relevance Gate)

```python
def should_abstain(dense_scores, sparse_scores, min_dense=0.2, min_sparse=8.0):
    max_dense = max(dense_scores)
    max_sparse = max(sparse_scores)
    print(f"Max dense: {max_dense:.3f}, Max sparse: {max_sparse:.3f}")
    
    if max_dense < min_dense and max_sparse < min_sparse:
        return True, "No relevant results found."
    return False, None

dense_s = [s for _, s in dense_ranking]
sparse_s = [s for _, s in sparse_ranking]

abstain, reason = should_abstain(dense_s, sparse_s)
if abstain:
    print("ABSTAIN:", reason)
else:
    print("PROCEED with retrieval.")
```

**Try**: Query `"xyz123nonexistent"` — does it abstain?

---

## Try This Exercises

1. **RRF k value**: Try k=30 vs k=100. How does fusion change?

2. **MMR λ tuning**: Try 0.5, 0.9. Does higher λ sacrifice diversity?

3. **Hybrid weights**: Weight dense 0.8 + sparse 0.2 before RRF.

4. **Real query**: Ask about “shipping cost” — does retrieval find it?

5. **Cache**: Store RRF scores in Redis for reuse.

---

## Next

Go to `../modules/04-generation/` for LLM integration and streaming.
