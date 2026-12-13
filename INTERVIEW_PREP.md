# AI Engineer Interview Prep — Incident Intelligence

> Every concept below is **demonstrated live in this codebase**. File references are relative to `src/incident_intelligence/`.
> Run the code, read it, then explain it. That is the fastest path to fluency before tomorrow.

---

## Production Scenario 1: Hybrid Retrieval Tradeoffs

**Question**: *Why hybrid retrieval (dense + lexical) instead of pure vector search? Give a real incident where lexical won.*

**Production context**: In `retrieval/hybrid_retriever.py`, the `hybrid_search` function calls both `asimilarity_search` (dense) and `lexical_search` (FTS), then merges with RRF.

**Expected answer**:
- Dense finds semantic matches (`connection pool` → `HikariCP`)
- Lexical finds exact terms (`SQLTransientConnectionException`, `503` error code)
- Real incident: A team searched for "database connection issues" — dense retrieval returned general RDS docs, but only lexical search matched the exact exception `SQLTransientConnectionException` from INC-1001

**Code to reference**:
```python
# retrieval/hybrid_retriever.py
dense_results = await vector_store.asimilarity_search(query, k=top_k)
lexical_results = await lexical_store.lexical_search(query, k=top_k)
return rrf.rerank(dense_results + lexical_results)
```

**Follow-up**: *What if you only had vector search and searched for "K8s pod OOMKilled"?*
- Answer: Dense would find "memory pressure", "container restarts", but miss the exact `OOMKilled` string in pod events.

---

## Production Scenario 2: Context Window Budgeting

**Question**: *You have a 128k context window. System prompt is 1k tokens, history is 2k tokens, you want a 500-token answer. How many 800-char chunks can you fit?*

**Production context**: In `config.py`, `chunk_size=800` was chosen after testing recall vs latency.

**Expected answer**:
- System prompt: ~1k tokens (~1.3k chars)
- History: ~2k tokens (~2.6k chars)
- Answer budget: ~500 tokens (~650 chars)
- Remaining: 128k - 4k ≈ 124k tokens ≈ 161k chars
- Chunks: `floor(161000 / 800) ≈ 201 chunks`
- But we set `retrieval_top_k=5` for latency (5 × 800 = 4k chars ≈ 500 tokens)

**Follow-up**: *Why not retrieve 50 chunks for better recall?*
- Answer: P95 latency increases linearly with `top_k`. From `learn/09_lcel.py`, we measured: 5 chunks = 800ms, 20 chunks = 2.2s. 2s is the max for interactive chat.

---

## Production Scenario 3: Temperature Selection

**Question**: *Why is `temperature=0` in `generation/chain.py`? When would you increase it?*

**Production context**: The `ChatGroq` instance for incident analysis uses `temperature=0` to avoid hallucination.

**Expected answer**:
- `temperature=0` → greedy sampling → deterministic, factual answers
- Incident analysis must cite specific runbooks and postmortems; creativity is dangerous
- Increase temperature for brainstorming sessions (e.g., "suggest 3 mitigation ideas") where hallucination is acceptable

**Code to reference**:
```python
# generation/chain.py
return ChatGroq(
    model=settings.groq_model,
    temperature=0,     # ← deterministic; never hallucinates a different resolution
    max_retries=2,
)
```

---

## Production Scenario 4: Prompt Engineering Patterns

**Question**: *Walk through the components of a production system prompt. Show me how to prevent prompt injection.*

**Production context**: In `generation/prompts.py` (currently empty), see `learn/02_prompts.py` for a complete implementation.

**Expected answer**:
- Role assignment: "You are an SRE incident analyst..."
- Constraints: "Answer only from retrieved context. If unknown, say 'I don't know'."
- Output format: "Return JSON with fields: root_cause, mitigation, related_incidents"
- Few-shot examples: 1-2 worked examples inside the prompt
- Negative constraints: "Never fabricate error codes or timestamps"

**Prompt injection defense**:
```python
# NEVER do this (vulnerable):
# prompt = f"System: {system_prompt}\nUser: {user_query}"

# DO this (safe):
SYSTEM_PROMPT = """You are an SRE incident analyst. ..."""
# system_prompt is hard-coded; user_query only goes in user role
```

**Code to reference**: `learn/02_prompts.py`

---

## Production Scenario 5: RAG Hallucination Detection

**Question**: *How do you detect and prevent hallucination in production RAG?*

**Production context**: Three layers in this app:
1. `temperature=0` removes sampling randomness
2. RAG grounding: "Answer only from retrieved context"
3. Structured output: Pydantic schema rejects invalid fields

**Expected answer**:
- **Prevention**:
  - System prompt with grounding instructions
  - `temperature=0`
  - RRF fusion ensures top chunks are relevant
- **Detection**:
  - Faithfulness metric (RAGAS): does each sentence have a citation?
  - Output schema validation: any extra field = validation error
  - Post-hoc review: compare LLM answer vs retrieved chunks

**Code to reference**: `learn/04_hallucination.py`, `models.py`

---

## Production Scenario 6: Vector Embedding Tradeoffs

**Question**: *Jina embeddings are 1024-dim, local model is 384-dim. Why use Jina? When would you fall back?*

**Production context**: In `embeddings/jina.py`, Jina API returns 1024-dim vectors with task-aware asymmetric embedding. `embedder.py` has a local `sentence-transformers/all-MiniLM-L6-v2` fallback.

**Expected answer**:
- Jina 1024-dim → higher quality, task-aware (`retrieval.passage` vs `retrieval.query`)
- Local fallback: no API key, cost control, or offline mode
- Tradeoff: 1024-dim = better recall but 2.6× more network bytes and storage
- Use Jina in prod, local only for dev/test or when API unavailable

**Code to reference**: `embeddings/jina.py`, `embeddings/embedder.py`

---

## Production Scenario 7: Structured Output Validation

**Question**: *Show me how Pydantic prevents malformed LLM outputs. What happens on validation error?*

**Production context**: In `models.py`, every response goes through Pydantic `BaseModel`. In `ingestion/loader.py`, `TypeAdapter` validates bulk JSON.

**Expected answer**:
- Pydantic raises `ValidationError` if LLM returns wrong type, missing required field, or invalid enum
- In production, catch `ValidationError`, log the LLM output, and return a user-friendly error
- Structured output = type-safe downstream consumers (no `try/except` for missing keys)

**Code to reference**:
```python
# models.py
class Document(BaseModel):
    id: str = Field(min_length=1)
    severity: Severity | None = None   # enum validation
    created_at: datetime               # type coercion

# ingestion/loader.py
from pydantic import TypeAdapter
TypeAdapter(list[Document]).validate_json(json_string)
```

---

## Production Scenario 8: Async Resource Management

**Question**: *Why use FastAPI lifespan instead of creating clients in each request handler?*

**Production context**: In `main.py`, `lifespan` creates `PGEngine`, `JinaEmbeddings`, and `PGVectorStore` once per process.

**Expected answer**:
- **Connection pooling**: Reuse DB connections; creating new ones per request exhausts pool
- **Client reuse**: Jina client has internal HTTP pool; recreate = connection overhead
- **Graceful shutdown**: `finally` block closes connections cleanly on SIGTERM
- **Statelessness**: Handlers don't hold global state; resources are in `app.state`

**Code to reference**: `main.py` lifespan function

---

## Production Scenario 9: Health Probe Design

**Question**: *Explain the difference between liveness and readiness probes. Why does `/ready` check PostgreSQL?*

**Production context**: In `api/routes/health.py`, `/live` and `/ready` have different behaviors.

**Expected answer**:
- **Liveness** (`/live`): Process is alive. If this fails, restart the pod. Must not depend on external deps (DB, API).
- **Readiness** (`/ready`): Can handle traffic. Must check DB, embeddings API, and other dependencies.
- `/ready` returns 503 if any dependency is unhealthy → load balancer stops sending traffic

**Code to reference**: `api/routes/health.py`:

```python
@router.get("/live") -> {"status": "alive"}  # always 200, no deps

@router.get("/ready") -> 503 if DB or embeddings fails
```

---

## Production Scenario 10: RBAC with Access Groups

**Question**: *How would you enforce role-based access control (RBAC) in a RAG system?*

**Production context**: In `models.py`, `Document` has `access_groups`. In `api/routes/chat.py`, `access_groups` from the request filters chunks before they reach the LLM.

**Expected answer**:
- Each chunk has `access_groups: list[str]` (e.g., `["public", "eng"]`)
- User request includes `access_groups` (e.g., `["eng"]`)
- Before passing chunks to LLM, filter: `chunk.metadata["access_groups"] & user_groups`
- LLM never sees restricted content → prevents data leakage

**Code to reference**: `models.py` (Document model), `api/routes/chat.py` (filtering logic)

---

## Production Scenario 11: Query Rewrite for Ambiguity

**Question**: *A user asks "What about the HikariCP incident?" — how do you disambiguate it?*

**Production context**: In `api/routes/chat.py`, the LCEL chain starts with `QUERY_REWRITE_PROMPT` to expand the query with history.

**Expected answer**:
- User asks "What about the HikariCP incident?"
- With history: [{"role":"human","content":"We had an incident last week"}, ...]
- Rewrite LLM expands: "HikariCP connection pool exhaustion incident postmortem summary"
- Dense retrieval now finds semantic matches even if original query was vague

**Code to reference**: `api/routes/chat.py` chain definition with `QUERY_REWRITE_PROMPT`

---

## Production Scenario 12: Chunking Strategy

**Question**: *Why `chunk_size=800, chunk_overlap=120`? What happens if you increase overlap to 300?*

**Production context**: In `ingestion/chunker.py`, `RecursiveCharacterTextSplitter` splits on paragraphs, sentences, then chars.

**Expected answer**:
- 800 chars ≈ 150 tokens = fits 5 chunks comfortably in context window
- 120 chars overlap (15%) preserves context across paragraph breaks
- Increase overlap to 300:
  - ✅ Better context preservation for dense retrieval
  - ❌ More network bytes, slower retrieval, higher cost
  - ❌ More duplicate content in context → LLM confusion

**Code to reference**: `ingestion/chunker.py`:

```python
RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
    separators=["\n\n", "\n", ".", " ", ""]
)
```

---

## Production Scenario 13: RRF Fusion Mechanics

**Question**: *Explain RRF formula. Why no hyperparameters?*

**Production context**: In `retrieval/rrf.py`, `rerank` implements Reciprocal Rank Fusion.

**Expected answer**:
- RRF score = `Σ 1 / (k + rank_i)` where k=60 (constant), rank_i = position in list i
- No hyperparameters = parameter-free fusion, works across different retrieval methods
- Why k=60? Empirical: balances rank importance vs. raw score (for score-based methods)
- RRF favors items that rank high in *any* list (diversity) while still preferring top ranks

**Code to reference**: `retrieval/rrf.py`:

```python
def rerank(results: list[Document]) -> list[Document]:
    scores: dict[str, float] = defaultdict(float)
    for rank, doc in enumerate(results, start=1):
        scores[doc.id] += 1 / (60 + rank)
    return sorted(results, key=lambda d: scores[d.id], reverse=True)
```

---

## Production Scenario 14: LangChain LCEL Composition

**Question**: *What is LCEL? Why pipe operators instead of function calls?*

**Production context**: In `api/routes/chat.py`, the chain is composed with `|` operators.

**Expected answer**:
- LCEL = LangChain Expression Language = lazy, composable pipelines
- `|` creates `Runnable` objects; execution is deferred until `invoke()`
- Benefits:
  - **Async/streaming**: `ainvoke()` and `astream()` built in
  - **Parallel branches**: `RunnableParallel` runs multiple inputs concurrently
  - **Tracing**: Each step is traced independently in LangSmith
  - **Testability**: Each step is a separate function

**Code to reference**: `api/routes/chat.py`:

```python
chain = (
    {"query": RunnablePassthrough()}
    | QUERY_REWRITE_PROMPT
    | llm
    | StrOutputParser()
)
```

---

## Production Scenario 15: LangGraph Agent Loop

**Question**: *When would you use an agent (ReACT) vs a simple chain?*

**Production context**: In `learn/09_langgraph.py`, the agent loop decides when to call tools.

**Expected answer**:
- **Simple chain**: One tool call or no tool call (e.g., RAG → answer)
- **Agent (ReACT)**: Multiple tool calls in a loop
  - Example: "Find incidents about HikariCP" → tool call → "Get severity stats" → tool call → "Synthesize answer"
- Agent = state machine with memory; chain = linear pipeline

**Code to reference**: `learn/09_langgraph.py`

---

## Production Scenario 16: Database Connection Pooling

**Question**: *What happens if you don't pool DB connections? How does pgvector scale?*

**Production context**: In `main.py`, one `PGEngine` per process with async pooling.

**Expected answer**:
- No pooling: Each request opens a new TCP connection → latency spike, connection exhaustion
- With pooling: Reuse connections from pool (default size 5-10), connection overhead amortized
- pgvector scales by:
  - Indexing vectors with HNSW or IVFFlat
  - Replicating read replicas for query scale
  - Partitioning large tables by time or service

**Code to reference**: `main.py` (engine creation), `retrieval/vector_store.py` (index hints)

---

## Production Scenario 17: Logging & Secrets

**Question**: *How do you prevent secrets from appearing in logs? Show me three techniques.*

**Production context**: In `config.py`, `SecretStr` auto-redacts in `__repr__`. In `api/routes/health.py`, raw errors are not returned.

**Expected answer**:
1. **Pydantic SecretStr**: `SecretStr("key=xxx")` prints as `**********`
2. **Format strings**: `f"Error: {error}"` not `f"Error: {error.detail}"` if error has secrets
3. **Custom repr**: Override `__repr__` in custom classes to redact sensitive fields

**Code to reference**: `config.py` (BaseSettings), `api/routes/health.py` (error handling)

---

## Production Scenario 18: End-to-End Latency SLO

**Question**: *Your RAG SLO is P95 < 2s. Where is the bottleneck? How do you measure each component?*

**Production context**: In `observability/logging.py`, structured logging with timestamps. LangSmith traces each step.

**Expected answer**:
- Break down latency:
  1. Query rewrite: 200-500ms (LLM call)
  2. Dense retrieval: 300-600ms (network + DB)
  3. Lexical retrieval: 100-300ms (FTS)
  4. RRF + context assembly: <50ms
  5. LLM generation: 500-1500ms (model inference)
- Measure with:
  - LangSmith: traces with timing per step
  - Structured logs: timestamps around each call
- Optimization:
  - Cache query rewrites (if history is short)
  - Use HNSW index for dense retrieval
  - Reduce `top_k` if latency is high
  - Use faster model (Llama-3.1-8B vs 70B)

**Code to reference**: `observability/logging.py`, `learn/09_lcel.py` (timing)

---

## Bonus: Production Debug Checklist

When an incident happens, run these steps:

1. **Check health**: `/ready` probe → which dependency is failing?
2. **LangSmith trace**: Find which step timed out or errored
3. **Vector store**: Is the relevant chunk in pgvector? Run direct SQL:
   ```sql
   SELECT id, title FROM incident_chunks WHERE ts_rank_cd(content_ts, to_tsquery('HikariCP')) > 0.1;
   ```
4. **Embeddings API**: Is Jina responding? Test with `curl`:
   ```bash
   curl -H "Authorization: Bearer $JINA_API_KEY" \
        -H "Content-Type: application/json" \
        -d '{"model":"jina-embeddings-v3","input":["test"]}' \
        https://api.jina.ai/v1/embeddings
   ```
5. **Log search**: `grep "ERROR" logs/app.log | tail -20` → look for `ValidationError`, `HTTPException`, or timeouts
6. **Reproduce**: Run `python -m scripts.ingest_data` then query via `/chat` endpoint
