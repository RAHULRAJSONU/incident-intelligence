# Practical Quickstart: Build a Mini RAG in 10 Minutes

> **Goal**: Understand the RAG flow by building a tiny working system—no framework, just core ideas.

---

## Step 0: Install Prerequisites

```bash
pip install langchain langchain-community langchain-google-genai unstructured pypdf python-dotenv
```

---

## Step 1: Fake a Document (No File Needed)

```python
# docs/sample.txt
"""
Q1: What is your refund policy?
A: We offer a 30-day money-back guarantee. Items must be unused.

Q2: Do you ship internationally?
A: Yes, we ship to 40+ countries. Shipping costs vary.

Q3: How do I contact support?
A: Email support@example.com or call 1-800-555-0199.
"""
```

---

## Step 2: Load & Chunk (Manually)

```python
from pathlib import Path

def load_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_text(text, max_len=256):
    sentences = text.replace("\n", " ").split(". ")
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) + 2 <= max_len:
            current += (". " if current else "") + s
        else:
            chunks.append(current.strip())
            current = s
    if current:
        chunks.append(current.strip())
    return chunks

doc = load_txt("docs/sample.txt")
chunks = chunk_text(doc)
print(f"Chunks: {len(chunks)}")
for i, c in enumerate(chunks):
    print(f"[{i}] {c[:80]}...")
```

**Observation**:
- What happens if sentences are too long?
- How would you preserve question/answer structure?

---

## Step 3: Create Tiny Embeddings (Sentence Transformers)

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = [model.encode(c) for c in chunks]
print(f"Embedding shape: {embeddings[0].shape}")

# Quick similarity check
def cosine(a, b):
    import numpy as np
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# What's the most similar chunk to "refund policy"?
query = "What is your refund policy?"
q_emb = model.encode(query)

for i, emb in enumerate(embeddings):
    score = cosine(q_emb, emb)
    print(f"Chunk {i}: {score:.3f}")
```

**Observation**:
- Which chunk scores highest? Why?

---

## Step 4: Hybrid Search (Naive Version)

```python
# Simple keyword + embedding combo
def hybrid_search(query, chunks, embeddings, model, k=2):
    q_emb = model.encode(query)
    scores = []
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        # Embedding score (cosine)
        e_score = cosine(q_emb, emb)
        # Keyword score (simple term overlap)
        q_tokens = set(query.lower().split())
        c_tokens = set(chunk.lower().split())
        k_score = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
        # Weighted hybrid
        scores.append((i, 0.7 * e_score + 0.3 * k_score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [chunks[i] for i, _ in scores[:k]]

result = hybrid_search("refund policy", chunks, embeddings, model)
print("\nTop result:")
print(result[0])
```

---

## Step 5: Generate Answer with LLM (Gemini)

```python
import os
from google.generativeai import configure, generate_text

os.environ["GEMINI_API_KEY"] = "your_key_here"
configure()

prompt = f"""
You are an AI assistant. Use ONLY the following context to answer the question.

Context:
{result[0]}

Question: What is your refund policy?
Answer:
"""

response = generate_text(prompt=prompt, model="models/gemini-3.5-flash")
print(response.result)
```

---

## Step 6: Add a Tiny Cache

```python
import hashlib
import json
from datetime import datetime

cache = {}

def cache_key(query, answer):
    k = hashlib.md5((query + answer).encode()).hexdigest()
    return k

def cached_generate(query, context):
    answer = context.split()[:10]  # dummy answer
    key = cache_key(query, answer)
    if key not in cache:
        cache[key] = {
            "query": query,
            "answer": answer,
            "timestamp": datetime.now().isoformat()
        }
    return cache[key]

print(cached_generate("refund", "30-day money-back guarantee..."))
```

---

## Try This Exercises

1. **Break the chunker**: Use a 10-word limit. What breaks? How would you fix it?

2. **Weight tuning**: Try `0.5 * e_score + 0.5 * k_score`. Does it change the top result?

3. **Add PII redaction**: Replace `example.com` and phone numbers in chunks before indexing.

4. **Add ACL**: Tag each chunk with `acl_groups=["public"]` or `["support"]`. Filter before search.

5. **Benchmark**: Time the embedding + search + LLM pipeline. Where is the bottleneck?

---

## Next

Go to `../modules/02-ingestion/01-loaders.md` for the real implementation.
