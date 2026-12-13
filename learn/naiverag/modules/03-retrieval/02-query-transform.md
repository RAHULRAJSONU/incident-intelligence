# Query Transformations

## Overview

Query transformations improve retrieval quality by generating multiple query variants or enhancing the query structure. NaiveRAG implements:

1. **History Condensation**: Merge conversation history into standalone query
2. **Multi-Query Paraphrasing**: Generate multiple query variants
3. **HyDE (Hypothetical Document Embeddings)**: Generate hypothetical answer document

## 1. History Condensation

### Problem

Chat conversations have context spread across turns:

```
User: "I need to reset my password."
Assistant: "I can help with that. Do you use the company portal?"
User: "Yes, I use the portal but I forgot my credentials."
```

The final query "I forgot my credentials" lacks context.

### Solution

Condense history into a standalone query:

```python
# Input
history = [
    {"role": "user", "content": "I need to reset my password."},
    {"role": "assistant", "content": "I can help with that. Do you use the company portal?"},
    {"role": "user", "content": "Yes, I use the portal but I forgot my credentials."}
]
query = "I forgot my credentials"

# Output
standalone_query = "I forgot my company portal login credentials and need to reset my password"
```

### Implementation

```python
async def condense_history(llm: LLM, history: list[dict[str, str]], 
                          query: str, max_turns: int = 6) -> str:
    """Condense conversation history into a standalone query."""
    
    # Limit history length
    history = history[-max_turns * 2:]  # user + assistant pairs
    
    # Build context
    context = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}"
        for msg in history if msg.get("content")
    )
    
    # Prompt LLM to condense
    system = (
        "You are a query condenser. Your task is to rewrite the latest user query "
        "to be standalone, incorporating important context from the conversation "
        "history. Keep it concise and preserve key details."
    )
    
    prompt = f"""Conversation history:
{context}

Current query: {query}

Standalone query:"""
    
    return await llm.aparse(
        system=system,
        prompt=prompt,
        schema=StandaloneQuery,
        max_tokens=500
    ).standalone_query
```

### Schema Definition

```python
class StandaloneQuery(BaseModel):
    standalone_query: str = Field(..., description="The standalone version of the query")
```

### When to Use

- **Enabled**: `RAG_QUERY_REWRITE=true`
- **Use cases**:
  - Chat applications
  - Multi-turn conversations
  - Context-dependent questions

---

## 2. Multi-Query Paraphrasing

### Problem

Users phrase questions differently than documents are written:

```
Query: "How do I reset my password?"
Documents: "Password recovery procedure", "Account access reset", "Forgot login credentials"
```

Single query may miss relevant documents.

### Solution

Generate multiple query variants to cover different phrasings:

```python
# Original query
query = "How do I reset my password?"

# Generated variants
variants = [
    "password recovery procedure",
    "account access reset",
    "forgot login credentials",
    "how to change password"
]
```

### Implementation

```python
async def generate_variants(llm: LLM, query: str, n_variants: int = 3) -> list[str]:
    """Generate multiple paraphrases of a query."""
    
    if n_variants <= 0:
        return [query]
    
    system = (
        "You are a query expansion expert. Given a user query, generate "
        f"{n_variants} different ways to phrase the same question. "
        "Keep each variant concise (1-5 words)."
    )
    
    prompt = f"""Original query: {query}

Generate {n_variants} alternative phrasings:

1. """
    
    result = await llm.aparse(
        system=system,
        prompt=prompt,
        schema=QueryVariants(n_variants=n_variants),
        max_tokens=500
    )
    
    # Filter empty variants
    return [v for v in result.variants if v.strip()]
```

### Schema Definition

```python
class QueryVariants(BaseModel):
    variants: list[str] = Field(..., description="List of query variants")
```

### Weighting

Variants are weighted differently:

```python
# First variant (original phrasing) gets full weight
# Paraphrases get reduced weight (they're lower confidence)
tasks = []
for i, q in enumerate(variants):
    w = 1.0 if i == 0 else 0.6  # First variant weighted higher
    tasks.append((f"dense_{i}", w, self._dense(q, flt)))
```

### When to Use

- **Enabled**: `RAG_MULTI_QUERY > 0` (default: 3)
- **Use cases**:
  - General semantic search
  - When query quality is variable
  - High recall requirements

### Trade-offs

| n_variants | Pros | Cons |
|------------|------|------|
| 0 | Fast, cheap | Lower recall |
| 1-3 | Good recall, low cost | Slight latency increase |
| 5-10 | High recall | Higher latency/cost |
| >10 | Diminishing returns | Unreasonable cost |

---

## 3. HyDE (Hypothetical Document Embeddings)

### Problem

Short queries lack context for embeddings:

```
Query: "What's the limit?"

Could mean:
- "What's the hotel booking limit?"
- "What's the API rate limit?"
- "What's the annual leave limit?"
```

Query embedding may be ambiguous.

### Solution

Generate a hypothetical document that would answer the query, then embed that:

```python
# Query
query = "What's the hotel limit?"

# Hypothetical document (generated by LLM)
hypothetical_doc = """Hotel Booking Limits

The maximum number of rooms you can book at once is 10. 
For corporate accounts, the daily spending limit is $2,500. 
Additional charges apply for extra guests beyond the first two.
"""

# Embed the document (not the query)
vec = embed(hypothetical_doc)
```

### Implementation

```python
async def generate_hyde(llm: LLM, query: str) -> str | None:
    """Generate a hypothetical document that would answer the query."""
    
    if llm is None:
        return None
    
    system = (
        "You are writing a manual section. Write a detailed section that would "
        "answer the following question. Include all relevant information."
    )
    
    prompt = f"""Question: {query}

Section:"""
    
    try:
        return await llm.aparse(
            system=system,
            prompt=prompt,
            schema=HyDEPassage,
            max_tokens=1000
        ).passage
    except Exception:
        return None
```

### Schema Definition

```python
class HyDEPassage(BaseModel):
    passage: str = Field(..., description="The hypothetical document passage")
```

### When to Use

- **Enabled**: `RAG_HYDE=true`
- **Use cases**:
  - Short, ambiguous queries
  - When embeddings are high-quality
  - Complex conceptual queries

### Trade-offs

| Scenario | HyDE Helpful? | Notes |
|----------|---------------|-------|
| Short query | ✅ Yes | Provides context |
| Long query | ❌ No | Query already detailed |
| Ambiguous query | ✅ Yes | Resolves ambiguity |
| Clear query | ❌ No | Adds unnecessary steps |

---

## Query Planning

### Integration

```python
@dataclass
class QueryPlan:
    standalone: str              # Condensed query
    variants: list[str]          # Paraphrases
    hyde_passage: str | None     # HyDE document
    keyword_query: str           # For BM25 (original or condensed)
    needs_retrieval: bool        # Skip if trivial
```

### Planning Function

```python
async def plan_query(
    llm: LLM | None,
    query: str,
    history: list[dict[str, str]],
    rewrite: bool = True,
    n_variants: int = 3,
    hyde: bool = False,
    max_history_turns: int = 6,
) -> QueryPlan:
    """Create a query plan with transformations."""
    
    # 1. Condense history if available
    if history and rewrite:
        standalone = await condense_history(llm, history, query, max_history_turns)
    else:
        standalone = query
    
    # 2. Generate variants (for dense search)
    if n_variants > 0 and rewrite:
        variants = await generate_variants(llm, standalone, n_variants)
        variants = [standalone] + variants  # Original is first
    else:
        variants = [standalone]
    
    # 3. Generate HyDE (optional)
    hyde_passage = None
    if hyde and llm is not None:
        hyde_passage = await generate_hyde(llm, standalone)
    
    # 4. Keyword query for BM25
    # Use original query for BM25 (preserves keywords)
    keyword_query = query if not rewrite else standalone
    
    return QueryPlan(
        standalone=standalone,
        variants=variants,
        hyde_passage=hyde_passage,
        keyword_query=keyword_query,
        needs_retrieval=True,
    )
```

### Example Flow

```python
# User input
query = "What's the limit?"
history = [
    {"role": "user", "content": "I need info about hotel policies"},
    {"role": "assistant", "content": "Which policy are you interested in?"},
    {"role": "user", "content": "What's the limit?"}
]

# Plan
plan = await plan_query(
    llm=llm,
    query=query,
    history=history,
    rewrite=True,
    n_variants=3,
    hyde=False
)

# Result
plan.standalone == "What is the hotel booking limit?"
plan.variants == [
    "What is the hotel booking limit?",
    "hotel reservation maximum",
    "hotel stay limit",
    "maximum hotel rooms"
]
plan.keyword_query == "What is the hotel booking limit?"
```

---

## Configuration

```python
# rag/config.py
query_rewrite: bool = True        # RAG_QUERY_REWRITE
multi_query: int = 3              # RAG_MULTI_QUERY
hyde: bool = False                # RAG_HYDE
max_history_turns: int = 6        # RAG_MAX_HISTORY_TURNS
```

### Recommended Settings

| Use Case | query_rewrite | multi_query | hyde |
|----------|---------------|-------------|------|
| Chat app | ✅ True | 3-5 | ❌ False |
| Simple search | ❌ False | 0 | ❌ False |
| Complex queries | ✅ True | 5-10 | ✅ True |
| Code search | ❌ False | 0 | ❌ False |

---

## Performance Impact

| Transformation | Latency | Cost | Recall |
|----------------|---------|------|--------|
| None | - | - | Baseline |
| History condense | Low | Low | +5-10% |
| Multi-query (3) | Medium | Medium | +10-20% |
| HyDE | High | High | +10-15% |

**Recommendation**: Start with `query_rewrite=True, multi_query=3` and enable HyDE only if needed.

---

## Testing

### Unit Tests

```python
def test_condense_history():
    history = [
        {"role": "user", "content": "I need help with password"},
        {"role": "user", "content": "I forgot it"}
    ]
    query = "How to reset?"
    
    result = await condense_history(llm, history, query)
    assert "password" in result
    assert "reset" in result

def test_generate_variants():
    variants = await generate_variants(llm, "password reset", n_variants=3)
    assert len(variants) == 4  # Original + 3 variants
    assert "password reset" in variants
```

### Integration Tests

1. Chat conversation → verify standalone query incorporates history
2. Query variants → verify multiple phrasings are generated
3. HyDE → verify hypothetical document is generated

---

## Summary

| Transformation | Purpose | When to Use |
|----------------|---------|-------------|
| History Condense | Context from chat | Multi-turn conversations |
| Multi-Query | Cover phrasing variations | General semantic search |
| HyDE | Resolve ambiguity | Short/complex queries |

**Pro Tip**: Use history condense for chat apps, multi-query for general search, and HyDE sparingly for complex queries.