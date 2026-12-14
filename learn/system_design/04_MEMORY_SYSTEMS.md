# Memory Systems

## Why Memory Matters

Agents need different types of memory for different purposes:

| Memory Type | Duration | Purpose | Example |
|-------------|----------|---------|---------|
| **Session** | Short-term (minutes-hours) | Working context, conversation state | "What was the last incident we discussed?" |
| **Semantic** | Long-term (persistent) | RAG, knowledge base | "Find incidents about HikariCP" |
| **Episodic** | Long-term (persistent) | Structured event records | "INC-1001 details: root cause, fix, timestamps" |
| **Procedural** | Short-term (seconds-minutes) | Agent skills, runbook cache | "How to restart Kafka service" |
| **Long-term** | Long-term (persistent) | Analytics, metrics | "MTBF by service, monthly" |

```
┌────────────────────────────────────────────────────────────────┐
│                    MEMORY HIERARCHY                            │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐   │
│  │                    LLM (Context Window)                │   │
│  │  - Current conversation                                │   │
│  │  - Tool results                                        │   │
│  │  - Working memory                                      │   │
│  └─────────────────────────┬──────────────────────────────┘   │
│                            │                                   │
│        ┌───────────────────┼───────────────────┐              │
│        │                   │                   │              │
│        ▼                   ▼                   ▼              │
│  ┌───────────┐    ┌───────────────┐    ┌───────────────┐     │
│  │ SESSION   │    │  SEMANTIC     │    │  EPISODIC     │     │
│  │  (Redis)  │    │  (pgvector)   │    │  (PostgreSQL) │     │
│  │ - Working │    │ - Documents   │    │ - Incidents   │     │
│  │ - Context │    │ - Embeddings  │    │ - Postmortems │     │
│  │ - History │    │ - Search      │    │ - Metrics     │     │
│  └───────────┘    └───────────────┘    └───────────────┘     │
│        │                   │                   │              │
│  ┌───────────┐    ┌───────────────┐    ┌───────────────┐     │
│  │ PROCEDURAL│    │  LONG-TERM    │    │  ANALYTICS    │     │
│  │  (Redis)  │    │  (PostgreSQL) │    │  (PostgreSQL) │     │
│  │ - Skills  │    │ - Aggregates  │    │ - Trends      │     │
│  │ - Runbooks│    │ - History     │    │ - Reporting   │     │
│  └───────────┘    └───────────────┘    └───────────────┘     │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

---

## Memory Type 1: Session Memory

**Purpose**: Short-term working memory for active conversations

### Key Characteristics
- **Duration**: 24 hours (TTL)
- **Storage**: Redis
- **Scope**: Per conversation (thread_id)
- **Purpose**: Maintain conversation state across turns

### What It Stores
```python
session:{thread_id} → {
    "messages": [
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ],
    "current_task": "investigate INC-1001",
    "context_window": {
        "incidents_seen": ["INC-1001", "INC-1002"],
        "services_discussed": ["HikariCP", "Kafka"]
    }
}
```

### Implementation (from `learn/memory_system/01_session_and_procedural.py`)

```python
import redis
import json

class SessionMemory:
    def __init__(self, redis_client: redis.Redis):
        self.redis = redis_client
        self.ttl_seconds = 86400  # 24 hours
    
    def save_conversation(self, thread_id: str, messages: list):
        """Save conversation state"""
        key = f"session:{thread_id}"
        data = {
            "messages": messages,
            "saved_at": datetime.utcnow().isoformat()
        }
        self.redis.setex(key, self.ttl_seconds, json.dumps(data))
    
    def get_conversation(self, thread_id: str) -> list:
        """Retrieve conversation (returns None if expired)"""
        key = f"session:{thread_id}"
        data = self.redis.get(key)
        return json.loads(data)["messages"] if data else []
    
    def update_task_context(self, thread_id: str, context: dict):
        """Update working context"""
        key = f"session:{thread_id}"
        existing = json.loads(self.redis.get(key) or "{}")
        existing["context_window"] = context
        self.redis.setex(key, self.ttl_seconds, json.dumps(existing))
```

### When to Use
- Multi-turn conversations
- Conversation state persistence
- Avoiding redundant context in every prompt

---

## Memory Type 2: Semantic Memory

**Purpose**: RAG over incident knowledge base

### Key Characteristics
- **Duration**: Persistent
- **Storage**: PostgreSQL with pgvector
- **Purpose**: Vector similarity search for documents

### Schema

```sql
CREATE TABLE incident_chunks (
    id UUID PRIMARY KEY,
    text TEXT,
    source_file VARCHAR(255),
    chunk_index INTEGER,
    metadata JSONB,  -- {"severity": "SEV-1", "service": "HikariCP"}
    embedding VECTOR(384)  -- 384-dimensional embedding
);

-- Efficient similarity search
CREATE INDEX idx_chunks_vector 
ON incident_chunks 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

### Implementation

```python
from psycopg import connect
from typing import List, Dict

class SemanticMemory:
    def __init__(self, conn):
        self.conn = conn
    
    def embed_and_store(self, documents: List[Dict]):
        """Embed documents and store in vector store"""
        for doc in documents:
            embedding = embed(doc["text"])  # Use embedding model
            self.conn.execute(
                """
                INSERT INTO incident_chunks 
                (id, text, source_file, chunk_index, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (doc["id"], doc["text"], doc["source"], doc["index"], 
                 json.dumps(doc["metadata"]), embedding)
            )
    
    def semantic_search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Find similar chunks"""
        query_embedding = embed(query)
        results = self.conn.execute(
            """
            SELECT text, metadata, 
                   1 - (embedding <=> %s) as similarity
            FROM incident_chunks
            ORDER BY similarity DESC
            LIMIT %s
            """,
            (query_embedding, top_k)
        ).fetchall()
        
        return [
            {"text": r[0], "metadata": json.loads(r[1]), "score": float(r[2])}
            for r in results
        ]
```

### When to Use
- Finding similar incidents
- RAG over knowledge base
- "Find incidents like X" queries

---

## Memory Type 3: Episodic Memory

**Purpose**: Structured incident records (postmortems)

### Key Characteristics
- **Duration**: Persistent
- **Storage**: PostgreSQL
- **Purpose**: Structured incident data with metadata

### Schema

```sql
CREATE TABLE incidents (
    incident_id VARCHAR(50) PRIMARY KEY,
    title TEXT,
    severity VARCHAR(10),
    service VARCHAR(100),
    root_cause TEXT,
    fix TEXT,
    lessons_learned TEXT,
    start_time TIMESTAMPTZ,
    end_time TIMESTAMPTZ,
    tags JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Fast lookups
CREATE INDEX idx_incidents_service ON incidents(service);
CREATE INDEX idx_incidents_severity ON incidents(severity);
CREATE INDEX idx_incidents_start_time ON incidents(start_time);
```

### Implementation

```python
class EpisodicMemory:
    def __init__(self, conn):
        self.conn = conn
    
    def ingest_incident(self, incident: Dict):
        """Store incident postmortem"""
        self.conn.execute(
            """
            INSERT INTO incidents 
            (incident_id, title, severity, service, root_cause, 
             fix, lessons_learned, start_time, end_time, tags)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                incident["incident_id"],
                incident["title"],
                incident["severity"],
                incident["service"],
                incident["root_cause"],
                incident["fix"],
                incident["lessons_learned"],
                incident["start_time"],
                incident["end_time"],
                json.dumps(incident["tags"])
            )
        )
    
    def get_incident(self, incident_id: str) -> Dict:
        """Retrieve incident by ID"""
        result = self.conn.execute(
            "SELECT * FROM incidents WHERE incident_id = %s",
            (incident_id,)
        ).fetchone()
        
        return {
            "incident_id": result[0],
            "title": result[1],
            "severity": result[2],
            "service": result[3],
            "root_cause": result[4],
            "fix": result[5],
            "lessons_learned": result[6],
            "start_time": result[7],
            "end_time": result[8],
            "tags": json.loads(result[9])
        }
    
    def search_incidents_by_service(self, service: str) -> List[Dict]:
        """Find all incidents for a service"""
        results = self.conn.execute(
            "SELECT * FROM incidents WHERE service = %s ORDER BY start_time DESC",
            (service,)
        ).fetchall()
        
        return [self._row_to_dict(r) for r in results]
```

### When to Use
- Incident lookup by ID
- Postmortem analysis
- Training data for agents

---

## Memory Type 4: Procedural Memory

**Purpose**: Agent skills and runbook cache

### Key Characteristics
- **Duration**: Short-term (1 hour TTL)
- **Storage**: Redis
- **Purpose**: Agent capabilities and operational procedures

### What It Stores

```python
# Agent skill registry
procedural:agent:{name} → {
    "name": "root_cause",
    "description": "Find root causes of incidents",
    "capabilities": ["find_root_cause", "analyze_incidents"],
    "runbooks": ["RB-2001", "RB-2002"]
}

# Runbook definitions
procedural:runbook:{id} → {
    "runbook_id": "RB-2001",
    "title": "HikariCP Connection Pool Recovery",
    "steps": [
        {"action": "check", "target": "hikaricp_connections_pending"},
        {"action": "terminate", "target": "postgres_backend"},
        {"action": "scale", "target": "pods", "value": "reduce"}
    ],
    "keywords": ["hikari", "connection", "pool", "exhausted"]
}
```

### Implementation

```python
class ProceduralMemory:
    def __init__(self, redis_client: redis.Redis):
        self.redis = redis_client
        self.ttl_seconds = 3600  # 1 hour
    
    def register_agent(self, agent: Dict):
        """Register agent capabilities"""
        key = f"procedural:agent:{agent['name']}"
        self.redis.setex(key, self.ttl_seconds, json.dumps(agent))
    
    def register_runbook(self, runbook: Dict):
        """Register runbook for fast lookup"""
        key = f"procedural:runbook:{runbook['runbook_id']}"
        self.redis.setex(key, self.ttl_seconds, json.dumps(runbook))
    
    def find_runbook_by_keyword(self, keyword: str) -> List[Dict]:
        """Find runbooks matching keyword"""
        # Scan all runbooks (in production, use search index)
        runbooks = []
        for key in self.redis.scan_iter("procedural:runbook:*"):
            data = json.loads(self.redis.get(key))
            if keyword.lower() in str(data).lower():
                runbooks.append(data)
        return runbooks
    
    def get_runbook(self, runbook_id: str) -> Dict:
        """Retrieve runbook by ID"""
        key = f"procedural:runbook:{runbook_id}"
        data = self.redis.get(key)
        return json.loads(data) if data else None
```

### When to Use
- Agent skill discovery
- Runbook lookup by keyword
- Caching frequently-accessed procedures

---

## Memory Type 5: Long-Term Memory

**Purpose**: Analytics and historical data

### Key Characteristics
- **Duration**: Persistent
- **Storage**: PostgreSQL
- **Purpose**: Metrics, trends, capacity planning

### Schema

```sql
CREATE TABLE incident_aggregates (
    date DATE,
    service VARCHAR(100),
    incident_count INTEGER,
    total_sev1 INTEGER,
    total_sev2 INTEGER,
    avg_mttr_minutes INTEGER,
    PRIMARY KEY (date, service)
);

CREATE TABLE reliability_metrics (
    metric_name VARCHAR(100),
    metric_value FLOAT,
    timestamp TIMESTAMPTZ,
    service VARCHAR(100),
    tags JSONB
);
```

### Implementation

```python
class LongTermMemory:
    def __init__(self, conn):
        self.conn = conn
    
    def ingest_daily_aggregates(self, aggregates: List[Dict]):
        """Store daily incident aggregates"""
        for agg in aggregates:
            self.conn.execute(
                """
                INSERT INTO incident_aggregates
                (date, service, incident_count, total_sev1, total_sev2, avg_mttr_minutes)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (date, service) DO UPDATE SET
                    incident_count = EXCLUDED.incident_count,
                    total_sev1 = EXCLUDED.total_sev1,
                    total_sev2 = EXCLUDED.total_sev2,
                    avg_mttr_minutes = EXCLUDED.avg_mttr_minutes
                """,
                (
                    agg["date"],
                    agg["service"],
                    agg["incident_count"],
                    agg["total_sev1"],
                    agg["total_sev2"],
                    agg["avg_mttr_minutes"]
                )
            )
    
    def get_mtbf_by_service(self, days: int = 30) -> Dict[str, float]:
        """Calculate Mean Time Between Failures"""
        results = self.conn.execute(
            """
            SELECT service, 
                   AVG(1.0 / incident_count) * %s as mtbf_days
            FROM incident_aggregates
            WHERE date >= NOW() - INTERVAL '%s days'
            GROUP BY service
            """,
            (days, days)
        ).fetchall()
        
        return {r[0]: float(r[1]) for r in results}
```

### When to Use
- Reliability metrics (MTBF, MTTR)
- Trend analysis
- Capacity planning

---

## Memory Orchestration Pattern

**Unified Interface for All Memory Types**

```python
class MemoryOrchestrator:
    """Single interface for all memory operations"""
    
    def __init__(self, redis_client, pg_conn, embedder):
        self.session = SessionMemory(redis_client)
        self.semantic = SemanticMemory(pg_conn)
        self.episodic = EpisodicMemory(pg_conn)
        self.procedural = ProceduralMemory(redis_client)
        self.long_term = LongTermMemory(pg_conn)
        self.embedder = embedder
    
    def handle_query(self, query: str, thread_id: str) -> Dict:
        """Handle a query using all memory types"""
        
        # 1. Session: Get conversation history
        history = self.session.get_conversation(thread_id)
        
        # 2. Classify query intent
        intent = classify_intent(query)
        
        # 3. Semantic: Find similar incidents
        semantic_results = []
        if intent in ["natural_language", "hybrid"]:
            semantic_results = self.semantic.semantic_search(query)
        
        # 4. Episodic: Look up structured incidents
        structured_results = []
        if intent in ["structured", "hybrid"]:
            # Extract entity IDs from query
            entities = extract_entities(query)
            for entity in entities:
                if entity.startswith("INC-"):
                    incident = self.episodic.get_incident(entity)
                    if incident:
                        structured_results.append(incident)
        
        # 5. Procedural: Find relevant runbooks
        runbooks = []
        if intent == "runbook":
            keywords = ["hikari", "kafka", "redis"]  # Extract from query
            for kw in keywords:
                runbooks.extend(self.procedural.find_runbook_by_keyword(kw))
        
        # 6. Synthesize answer
        answer = synthesize_answer(
            query=query,
            history=history,
            semantic=semantic_results,
            structured=structured_results,
            runbooks=runbooks
        )
        
        # 7. Update session memory
        self.session.save_conversation(thread_id, [
            {"role": "user", "content": query},
            {"role": "assistant", "content": answer}
        ])
        
        return {"answer": answer, "sources": [...]}
```

---

## Memory Access Patterns

### Pattern 1: Multi-Turn Conversation

```
User: "What happened in INC-1001?"
→ Session: Get history (empty)
→ Episodic: Get INC-1001
→ Answer: "[INC-1001 details]"
→ Session: Save conversation

User: "How did we fix it?"
→ Session: Get history (includes INC-1001 context)
→ Episodic: Get INC-1001 fix
→ Answer: "[Fix from INC-1001]"
→ Session: Save conversation
```

### Pattern 2: RAG with Memory Fusion

```
User: "Find similar incidents to INC-1001"
→ Session: Get history
→ Semantic: Find vector-similar incidents
→ Episodic: Get INC-1001 details
→ Synthesizer: Combine semantic + episodic
→ Answer: "Similar incidents: INC-1002, INC-1003 (both HikariCP)"
```

### Pattern 3: Skill-Based Routing

```
User: "How do we restart Kafka?"
→ Session: Get history
→ Procedural: Find runbook with "kafka", "restart" keywords
→ Answer: "[Runbook steps]"
→ Session: Save conversation
```

---

## Best Practices

### 1. TTL Management
- **Session**: 24 hours (recent conversations only)
- **Procedural**: 1 hour (runbooks change frequently)
- **Semantic**: Persistent (knowledge base)
- **Episodic**: Persistent (historical records)

### 2. Cache Invalidation
- Update procedural memory when runbooks change
- Re-embed documents when knowledge base updates
- Clear session memory on user logout

### 3. Query Routing
- Route by intent to use appropriate memory
- Fallback across memory types
- Combine results intelligently

### 4. Cost Control
- Cache LLM calls (session memory)
- Batch embeddings (semantic memory)
- Use approximate nearest neighbor (ANN) search

---

## Next: Production Patterns → [05_PRODUCTION_PATTERNS.md](05_PRODUCTION_PATTERNS.md)