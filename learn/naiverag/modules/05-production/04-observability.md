# Observability

## Overview

NaiveRAG implements comprehensive observability with logging, metrics, and audit trails. This enables monitoring, debugging, and performance optimization.

## 🧪 Practical Lab: Observability

### Mini-Project: Add Logging to Your Mini RAG

**Goal**: Add structured logging to your RAG pipeline.

**Requirements**:
- Each log line must include `request_id` (generated per-query)
- Log all major stages: query received, retrieval, generation, completed
- Include latency breakdown per stage

**Example**:
```json
{
    "event": "retrieval_complete",
    "timestamp": "2024-01-15T10:30:00Z",
    "request_id": "abc123",
    "n_results": 8,
    "latency_ms": 45
}
```

---

### Exercise 1: Prometheus Metrics

**Goal**: Add counters for queries, errors, guardrail blocks.

**Try**:
```python
QUERY_COUNT.inc(labels={"status": "ok", "cached": "false"})
GUARDRAIL_BLOCKS.inc(labels={"reason": "prompt_injection"})
```

**Bonus**: Add a histogram for query latency (bucketed: 0.5s, 1s, 2s, 5s, 10s).

---

### Exercise 2: Audit Trail

**Goal**: Store queries + answers in SQLite.

**Schema**:
```sql
CREATE TABLE query_log (
    request_id TEXT PRIMARY KEY,
    query TEXT,
    answer TEXT,
    grounded BOOLEAN,
    latency_ms TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Test**: Run 5 queries, verify 5 rows in database.

---

### Debugging Tips

- **Missing logs**: Check log level (set to `DEBUG` for full trace)
- **No latency data**: Add timing with `time.perf_counter()`
- **Request IDs**: Use `uuid.uuid4().hex` for unique IDs

---

## When Observability Fails (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| No logs | Logger not configured | Set up `logging.basicConfig` |
| Metrics not updating | Wrong labels or counter names | Match Prometheus metric names |
| Audit trail empty | Database write errors | Wrap in try/except, log exceptions |

---

## Bonus Challenge: Log-to-Metrics Pipeline

**Goal**: Parse logs and compute metrics in real time.

**Idea**: Use `tail -f` on log file, count events per minute.

**Try**: Build a simple Python script that reads logs and prints queries/sec, error rate.

## Three Layers of Observability

### 1. Logging

Structured JSON logs with request IDs.

### 2. Prometheus Metrics

Counters and histograms for key operations.

### 3. Audit Trails

Query logs for compliance and debugging.

## Logging

### Structured Logging

```python
import logging
import json

def log_event(logger, event: str, level=logging.INFO, **kwargs):
    """Log structured event."""
    
    record = {
        "event": event,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **kwargs
    }
    
    if logger.level <= level:
        logger.log(level, json.dumps(record))
```

### Request Context

```python
import contextvars

request_id_var = contextvars.ContextVar("request_id", default="-")

class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id_var.get()
        return True

# Add to logger
logger.addFilter(RequestIdFilter())
```

### Example Logs

```json
{
    "event": "query_planning",
    "timestamp": "2024-01-15T10:30:00Z",
    "request_id": "abc123",
    "latency_ms": 150
}
```

### Integration

```python
# In service.py
request_id = request_id_var.get()
if request_id_var.get() == "-":
    request_id = uuid.uuid4().hex
    request_id_var.set(request_id)

log_event(log, "query received", tenant=principal.tenant_id, request_id=request_id)

# ... during query processing ...
log_event(log, "retrieval finished", n_results=len(results), request_id=request_id)

# ... at the end ...
log_event(log, "query completed", 
          grounded=answer.grounded, 
          latency_ms=answer.latency_ms,
          request_id=request_id)
```

## Prometheus Metrics

### Counters

```python
from prometheus_client import Counter, Histogram

QUERY_COUNT = Counter(
    "rag_query_total",
    "Total queries",
    ["tenant", "status", "cached"]
)

GUARDRAIL_BLOCKS = Counter(
    "rag_guardrail_blocks_total",
    "Guardrail blocks",
    ["reason"]
)

INGEST_DOCS = Counter(
    "rag_ingest_docs_total",
    "Documents ingested",
    ["status"]
)

INGEST_CHUNKS = Counter(
    "rag_ingest_chunks_total",
    "Chunks ingested"
)
```

### Histograms

```python
QUERY_LATENCY = Histogram(
    "rag_query_latency_seconds",
    "Query latency",
    buckets=[0.5, 1, 2, 5, 10, 30, 60]
)

STAGE_LATENCY = Histogram(
    "rag_stage_latency_seconds",
    "Stage latency",
    ["stage"]
)
```

### Timing Context

```python
from contextlib import contextmanager

@contextmanager
def timed(stage: str, latency: dict | None = None):
    """Context manager for timing stages."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        if latency is not None:
            latency[stage] = round(elapsed * 1000, 2)
        STAGE_LATENCY.labels(stage=stage).observe(elapsed)
```

### Integration

```python
# In service.py - stream method
latency: dict[str, float] = {}

with timed("query_planning", latency):
    plan = await plan_query(...)

with timed("retrieval", latency):
    candidates = await self.retriever.retrieve(...)

with timed("rerank", latency):
    ranked = await self.reranker.rerank(...)

# Record metrics
QUERY_LATENCY.observe(time.perf_counter() - t0)
QUERY_COUNT.labels(
    tenant=principal.tenant_id,
    status="ok",
    cached="false"
).inc()
```

## Audit Trails

### Query Log

```python
class Registry:
    def __init__(self, db_path: Path):
        self._db = sqlite3.connect(str(db_path))
        self._create_tables()
    
    def _create_tables(self):
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS query_log (
                request_id TEXT PRIMARY KEY,
                tenant_id TEXT,
                query TEXT,
                answer TEXT,
                chunk_ids TEXT,
                grounded BOOLEAN,
                latency_ms TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT,
                rating INTEGER,  -- 1 or -1
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (request_id) REFERENCES query_log(request_id)
            )
        """)
        self._db.commit()
    
    def log_query(self, request_id: str, tenant_id: str, query: str, 
                 answer: str, chunk_ids: list[str], grounded: bool, 
                 latency_ms: dict[str, float]):
        """Log a query to the audit trail."""
        
        self._db.execute("""
            INSERT OR REPLACE INTO query_log 
            (request_id, tenant_id, query, answer, chunk_ids, grounded, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            request_id,
            tenant_id,
            query,
            answer,
            json.dumps(chunk_ids),
            1 if grounded else 0,
            json.dumps(latency_ms)
        ))
        self._db.commit()
```

### Feedback System

```python
class Feedback(BaseModel):
    request_id: str
    rating: int  # 1 for thumbs up, -1 for thumbs down
    comment: str | None = None
```

### Integration

```python
# In service.py - after answer
def _finish(self, principal: Principal, query: str, answer: Answer, 
           results: list[ScoredChunk], t0: float, key: str | None):
    # ... cache update ...
    
    # Log to audit trail
    try:
        self.index.registry.log_query(
            request_id=answer.request_id,
            tenant_id=principal.tenant_id,
            query=query,
            answer=answer.answer,
            chunk_ids=[r.chunk.chunk_id for r in results],
            grounded=answer.grounded,
            latency_ms=answer.latency_ms,
        )
    except Exception:
        log.exception("Audit log write failed")
```

## Health Checks

### Endpoint

```python
@app.get("/healthz")
def healthz():
    """Liveness probe."""
    return {"status": "ok"}

@app.get("/readyz")
def readyz():
    """Readiness probe."""
    # Check dependencies
    try:
        # Check vector store
        index.vectors.refresh_if_stale()
        
        # Check registry
        index.registry.get_document_count()
        
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
```

### Metrics Endpoint

```python
@app.get("/metrics")
def metrics():
    """Prometheus metrics."""
    return Response(
        generate_latest(),
        media_type="text/plain"
    )
```

## Performance Metrics

### Latency Breakdown

```python
# Log full latency breakdown
log_event(log, "query completed", 
          latency_ms={
              "query_planning": latency.get("query_planning"),
              "retrieval": latency.get("retrieval"),
              "rerank": latency.get("rerank"),
              "mmr": latency.get("mmr"),
              "generation": latency.get("generation"),
              "total": latency.get("total"),
          })
```

### Token Usage

```python
# Log token usage
if answer.usage:
    log_event(log, "token_usage",
              prompt_tokens=answer.usage.get("prompt_tokens"),
              completion_tokens=answer.usage.get("completion_tokens"),
              total_tokens=answer.usage.get("total_tokens"))
```

## Dashboard Metrics

### Key Metrics to Monitor

| Metric | Alert Threshold | Purpose |
|--------|-----------------|---------|
| `rag_query_total` | - | Query volume |
| `rag_stage_latency_seconds` | >5s | Performance issues |
| `rag_guardrail_blocks_total` | >10/min | Potential attacks |
| `rag_query_error_total` | >1/min | Errors |
| `cache_hit_ratio` | <50% | Cache optimization |

### Alerting Examples

```python
# High latency alert
if latency.get("generation", 0) > 5000:
    log_event(log, "alert_high_generation_latency", 
              latency_ms=latency["generation"])

# High error rate
if error_rate > 0.05:  # 5%
    log_event(log, "alert_high_error_rate", error_rate=error_rate)
```

## End-to-End Example

### Query Flow with Observability

```python
async def stream(self, query: str, principal: Principal, ...):
    # Request ID
    request_id = request_id_var.get()
    if request_id == "-":
        request_id = uuid.uuid4().hex
        request_id_var.set(request_id)
    
    t0 = time.perf_counter()
    latency: dict[str, float] = {}
    
    # Log start
    log_event(log, "query received", 
              tenant=principal.tenant_id, 
              request_id=request_id)
    
    # Guardrails
    g = check_query(query, self.s.max_query_chars)
    if not g.ok:
        QUERY_COUNT.labels(tenant=principal.tenant_id, status="blocked").inc()
        GUARDRAIL_BLOCKS.labels(reason=g.reason).inc()
        yield {"type": "error", "message": g.reason}
        return
    
    # Cache check
    # ...
    
    # Query planning
    with timed("query_planning", latency):
        plan = await plan_query(...)
    log_event(log, "query_planning_complete", 
              rewritten=plan.standalone != query,
              request_id=request_id)
    
    # Retrieval
    with timed("retrieval", latency):
        candidates = await self.retriever.retrieve(...)
    log_event(log, "retrieval_complete", 
              n_candidates=len(candidates),
              request_id=request_id)
    
    # Rerank
    with timed("rerank", latency):
        ranked = await self.reranker.rerank(...)
    
    # MMR
    with timed("mmr", latency):
        ranked = mmr(...)
    
    # Generation
    with timed("generation", latency):
        async for ev in self.llm.stream_answer(...):
            # ... yield events ...
    
    # Log completion
    latency["total"] = round((time.perf_counter() - t0) * 1000, 2)
    log_event(log, "query_completed", 
              grounded=answer.grounded,
              latency_ms=latency,
              usage=answer.usage,
              request_id=request_id)
    
    # Audit log
    self.index.registry.log_query(...)
```

## Best Practices

### 1. Include Request IDs in All Logs

```python
log_event(log, "event", request_id=request_id, ...)
```

### 2. Log Latency Breakdowns

```python
log_event(log, "operation", 
          latency_ms={"stage1": 100, "stage2": 200, "total": 300})
```

### 3. Alert on Anomalies

```python
# Check for unusual patterns
if query_count > 10000:  # Sudden spike
    alert("High query volume detected")
```

### 4. Retention Policies

```python
# Query logs
# - Real-time: 7 days
# - Analytics: 1 year
# - Compliance: 7 years
```

## Testing

### Unit Tests

```python
def test_log_event():
    import io
    import logging
    
    # Set up logger
    logger = logging.getLogger("test")
    handler = logging.StreamHandler(io.StringIO())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    
    # Log event
    log_event(logger, "test_event", key="value")
    
    # Verify
    output = handler.stream.getvalue()
    assert "test_event" in output
    assert "value" in output
```

### Integration Tests

1. **Logging**:
   - Query → verify JSON logs with request_id
   - Check all stages logged

2. **Metrics**:
   - Query → verify Prometheus metrics updated
   - Check counter values

3. **Audit Trail**:
   - Query → verify database entry created
   - Check feedback storage

## Summary

| Layer | Implementation |
|-------|----------------|
| **Logging** | Structured JSON with request_id |
| **Metrics** | Prometheus counters/histograms |
| **Audit Trail** | Query log + feedback table |
| **Health** | /healthz, /readyz endpoints |

**Pro Tip**: Observability is your eyes and ears in production. Always include request IDs in logs, and set up alerts for anomalies.