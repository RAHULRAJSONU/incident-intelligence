# Practical Lab 6: Generation with Citations & Streaming

> **Goal**: Build a minimal RAG generator with inline citations and SSE streaming.

---

## Step 0: Install & Setup

```bash
pip install google-generativeai
```

```python
import os
os.environ["GEMINI_API_KEY"] = "your_api_key_here"
```

---

## Step 1: Basic RAG Prompt

```python
from google.generativeai import generate_text

context = """
[1] Refund policy: 30-day money-back guarantee. Items must be unused.
[2] Shipping: Free over $50. 3-5 business days for domestic orders.
"""

query = "What is your refund policy?"

prompt = f"""
You are an AI assistant. Use ONLY the numbered context below to answer.
Reply with "[n]" citations inline.

Context:
{context}

Question: {query}
Answer:
"""

response = generate_text(prompt=prompt, model="models/gemini-3.5-flash")
print(response.result)
```

---

## Step 2: Citation Mapping

```python
def map_citations(answer, chunks):
    import re
    citations = []
    for match in re.finditer(r"\[(\d+)\]", answer):
        idx = int(match.group(1)) - 1
        if 0 <= idx < len(chunks):
            citations.append({"index": idx, "chunk": chunks[idx]})
    return citations

answer = response.result
chunks = [context.split("\n")[0], context.split("\n")[1]]
citations = map_citations(answer, chunks)

print("\nAnswer:", answer)
print("Citations:")
for c in citations:
    print(f"  [{c['index']}] {c['chunk'][:60]}...")
```

---

## Step 3: Streaming (SSE Style)

```python
import asyncio
import json

async def stream_answer(query, chunks):
    context = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(chunks))
    prompt = f"""
    Answer this using only the numbered context. Use inline [n] citations.
    Context:
    {context}
    Question: {query}
    """
    
    # Simulate streaming (in real code, use generate_text_stream)
    response = generate_text(prompt=prompt, model="models/gemini-3.5-flash")
    
    # Split response into chunks
    words = response.result.split()
    for i, word in enumerate(words):
        yield json.dumps({"token": word, "done": i == len(words) - 1})
        await asyncio.sleep(0.02)  # Simulate delay

async def main():
    chunks = [
        "30-day money-back guarantee.",
        "Free shipping over $50."
    ]
    
    async for chunk in stream_answer("What is your refund policy?", chunks):
        data = json.loads(chunk)
        print(data["token"], end=" ", flush=True)
        if data["done"]:
            print()  # newline

# asyncio.run(main())  # Uncomment to run
```

---

## Step 4: Real-world Test

```python
# Fake doc set
docs = [
    "Refund policy: 30-day money-back guarantee. Items must be unused.",
    "Shipping: Free over $50. 3-5 business days for domestic orders.",
    "International shipping: Available to 40+ countries.",
    "Contact: support@example.com or 1-800-555-0199.",
]

# Embed (reusing Lab 4 code)
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
doc_emb = [model.encode(d) for d in docs]

# Query
query = "How much is shipping?"
q_emb = model.encode(query)

# Dense search
scores = [doc_emb[i] @ q_emb / (np.linalg.norm(doc_emb[i]) * np.linalg.norm(q_emb)) for i in range(len(docs))]
ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

# Top 2
top_chunks = [r[0] for r in ranked[:2]]

# Generate
context = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(top_chunks))
prompt = f"""
Answer using ONLY this context. Use inline [n] citations.

Context:
{context}

Question: {query}
Answer:
"""

response = generate_text(prompt=prompt, model="models/gemini-3.5-flash")
print("\nAnswer:", response.result)
print("Sources:", top_chunks)
```

---

## Try This Exercises

1. **Citation hallucination**: Ask “What is AI?” — does it cite docs? Should it abstain?

2. **Streaming UX**: Add a simple HTML page that shows streaming tokens in real-time.

3. **PII scrub**: Post-process answer to redact emails/phones before returning.

4. **Caching**: Cache prompts + responses. When to invalidate?

5. **Cost control**: Limit token budget in generation prompt.

---

## Next

Go to `../modules/05-production/` for ACL, caching, and observability.
