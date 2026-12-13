# Memory System for Incident Intelligence

This module implements **5 types of memory** for the incident intelligence system:

## Memory Types

### 1. Session Memory (Redis)
**Purpose:** Short-term working memory for active conversations

**What it stores:**
- Active conversation state (messages, context)
- Current task being investigated
- Task history for context

**Redis keys:** `session:{thread_id}`

**Features:**
- Auto-cleanup after 24 hours (TTL)
- Thread isolation per conversation
- Real-time state updates

### 2. Semantic Memory (PostgreSQL + pgvector)
**Purpose:** RAG over incident knowledge base

**What it stores:**
- Document chunks with vector embeddings
- Metadata (severity, service, date)
- Similarity search for incident patterns

**Features:**
- PostgreSQL with pgvector extension
- Efficient cosine similarity search
- Metadata filtering

### 3. Episodic Memory (PostgreSQL)
**Purpose:** Structured incident records (postmortems)

**What it stores:**
- Full incident details (ID, title, severity)
- Root cause analysis
- Corrective actions (fix)
- Lessons learned
- Timestamps and metadata

**Features:**
- Full-text search capabilities
- Indexing for fast lookups
- Historical analytics support

### 4. Procedural Memory (Redis)
**Purpose:** Agent skills and runbook cache

**What it stores:**
- Agent capability registry
- Runbook definitions (steps, keywords)
- Decision rules for task routing

**Redis keys:** `procedural:agent:{name}`, `procedural:runbook:{id}`

**Features:**
- 1-hour TTL for runbooks
- Keyword-based search
- Fast skill lookup for agents

### 5. Long-Term Memory (PostgreSQL)
**Purpose:** Analytics and historical data

**What it stores:**
- Daily incident aggregates
- Service reliability metrics (MTBF, MTTR)
- Trend analysis

**Features:**
- Aggregated metrics for reporting
- Historical reliability tracking
- Capacity planning support

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    MEMORY ORCHESTRATOR                       │
│  (Unified interface for all memory types)                   │
└─────────────────────────┬───────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
   ┌────▼────┐      ┌─────▼──────┐    ┌────▼────┐
   │ SESSION │      │  SEMANTIC  │    │ EPILOGICAL│
   │  (Redis)│      │  (pgvector)│    │ (Postgres)│
   └─────────┘      └────────────┘    └───────────┘
        │                 │                 │
   ┌────▼────┐      ┌─────▼──────┐    ┌────▼────┐
   │ PROCEDURAL│    │  LONG-TERM │    │ ANALYTICS │
   │  (Redis)│      │  (Postgres)│    │  (Postgres)│
   └─────────┘      └────────────┘    └───────────┘
```

## Usage Example

```python
from learn.memory_system_29 import MemoryOrchestrator, get_redis_client
from incident_intelligence.embeddings.embedder import Embedder

# Initialize
redis_client = get_redis_client()
embedder = Embedder()
memory = MemoryOrchestrator(redis_client, embedder)

# Handle a query (uses all memory types)
result = memory.handle_query(
    query="What happened in INC-1001?",
    thread_id="session-123"
)

# Ingest a new incident
memory.ingest_incident_for_memory({
    "incident_id": "INC-NEW-001",
    "title": "Cache stampede",
    "severity": "SEV-2",
    "service": "auth-service",
    "root_cause": "Bulk TTL expiry",
    "fix": "Added jitter to TTLs",
    "lessons_learned": "Synchronised TTLs cause stampedes"
})
```

## Setup Requirements

### PostgreSQL with pgvector

```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create vector index for efficient similarity search
CREATE INDEX idx_incident_chunks_vector 
ON incident_chunks 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

### Redis Connection

Set these environment variables:
```
REDIS_API_HOST=localhost
REDIS_API_PORT=6379
REDIS_API_KEY=your_password
```

### Dependencies

```bash
uv add redis psycopg[binary] langchain langchain-community langgraph python-dotenv
```

## Files

- `29_memory_system.py` — Complete implementation
- `distributed_agents/shared.py` — Sample runbooks (used by procedural memory)
- `a2a_agents/shared.py` — Agent configuration (ports, endpoints)

## Next Steps

1. **Connect to Redis:** Update `REDIS_API_HOST` and `REDIS_API_KEY` in `.env`
2. **Setup PostgreSQL:** Enable pgvector and create vector index
3. **Ingest existing incidents:** Use `ingest_incident_for_memory()` for all past incidents
4. **Deploy agents:** Each agent can use `ProceduralMemory` to fetch runbooks efficiently
