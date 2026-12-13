"""
CONCEPT: Multi-Type Memory Architecture for Incident Intelligence
==================================================================
This module implements different types of memory for an SRE incident
intelligence system using Redis (short-term, caching) and PostgreSQL
(long-term, structured records).

Types of memory:
  1. SessionMemory     — Redis: conversation state, task context
  2. SemanticMemory    — PostgreSQL pgvector: vector embeddings + metadata
  3. EpisodicMemory    — PostgreSQL: structured incident records
  4. ProceduralMemory  — Redis: agent skill registry, runbook cache
  5. LongTermMemory    — PostgreSQL: historical incident analytics

Run: uv run python learn/29_memory_system.py
Requires: REDIS_API_HOST, REDIS_API_KEY, DATABASE_URL in .env
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import redis
from dotenv import load_dotenv
from langchain_community.vectorstores import pgvector
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from incident_intelligence.embeddings.embedder import Embedder

# Load environment variables
load_dotenv()

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

REDIS_HOST = os.getenv("REDIS_API_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_API_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_API_KEY")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/incident_rag"
)

VECTOR_TABLE_NAME = os.getenv("VECTOR_TABLE_NAME", "incident_chunks")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))


# ---------------------------------------------------------------------------
# 1. REDIS CLIENT BUILDER
# ---------------------------------------------------------------------------

def get_redis_client(
    host: str = REDIS_HOST,
    port: int = REDIS_PORT,
    password: str | None = REDIS_PASSWORD,
    decode_responses: bool = True,
) -> redis.Redis:
    """
    Create a Redis client with connection pooling.
    For Azure Cache for Redis or similar managed services,
    set host to the full hostname (e.g. mycache.redis.cache.windows.net).
    """
    return redis.Redis(
        host=host,
        port=port,
        password=password,
        decode_responses=decode_responses,
        health_check_interval=30,
        socket_connect_timeout=5,
        socket_keepalive=True,
    )


# ---------------------------------------------------------------------------
# 2. SESSION MEMORY (Short-term, Working Memory)
# ---------------------------------------------------------------------------

@dataclass
class SessionState:
    """Represents the state of an ongoing incident investigation session."""
    thread_id: str
    user_id: str
    created_at: datetime
    last_activity: datetime
    messages: list[dict[str, str]]
    current_task: str | None = None
    task_history: list[str] = None
    context_window: list[dict[str, str]] = None
    
    def __post_init__(self):
        if self.task_history is None:
            self.task_history = []
        if self.context_window is None:
            self.context_window = []
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "messages": self.messages,
            "current_task": self.current_task,
            "task_history": self.task_history,
            "context_window": self.context_window,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        return cls(
            thread_id=data["thread_id"],
            user_id=data["user_id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_activity=datetime.fromisoformat(data["last_activity"]),
            messages=data["messages"],
            current_task=data.get("current_task"),
            task_history=data.get("task_history", []),
            context_window=data.get("context_window", []),
        )


class SessionMemory:
    """
    Short-term memory for conversation sessions using Redis.
    
    Stores:
      - Active conversation state
      - Task context (what are we investigating?)
      - Recent message history (last N turns)
    
    Redis key pattern: session:{thread_id}
    TTL: 24 hours (auto-cleanup after session expires)
    """
    
    def __init__(self, redis_client: redis.Redis, ttl_seconds: int = 86400):
        self._redis = redis_client
        self._ttl = ttl_seconds
    
    def _key(self, thread_id: str) -> str:
        return f"session:{thread_id}"
    
    def create_session(
        self,
        thread_id: str | None = None,
        user_id: str = "anonymous",
    ) -> SessionState:
        """Create a new session with given or generated thread_id."""
        thread_id = thread_id or str(uuid.uuid4())
        now = datetime.now()
        state = SessionState(
            thread_id=thread_id,
            user_id=user_id,
            created_at=now,
            last_activity=now,
            messages=[],
        )
        self._save(state)
        return state
    
    def get_session(self, thread_id: str) -> SessionState | None:
        """Retrieve a session by thread_id."""
        key = self._key(thread_id)
        data = self._redis.get(key)
        if not data:
            return None
        return SessionState.from_dict(json.loads(data))
    
    def update_session(
        self,
        thread_id: str,
        messages: list[dict[str, str]] | None = None,
        current_task: str | None = None,
        context_window: list[dict[str, str]] | None = None,
    ) -> SessionState:
        """Update session state and refresh TTL."""
        state = self.get_session(thread_id)
        if not state:
            raise ValueError(f"Session {thread_id} not found")
        
        now = datetime.now()
        if messages:
            state.messages.extend(messages)
        if current_task:
            state.task_history.append(current_task)
            state.current_task = current_task
        if context_window:
            state.context_window = context_window
        
        state.last_activity = now
        self._save(state)
        return state
    
    def _save(self, state: SessionState) -> None:
        """Save session to Redis with TTL."""
        key = self._key(state.thread_id)
        self._redis.setex(
            key,
            self._ttl,
            json.dumps(state.to_dict()),
        )
    
    def delete_session(self, thread_id: str) -> bool:
        """Delete a session."""
        return bool(self._redis.delete(self._key(thread_id)))
    
    def get_task_history(self, thread_id: str) -> list[str]:
        """Get the task history for a session."""
        state = self.get_session(thread_id)
        return state.task_history if state else []
    
    def get_context_window(self, thread_id: str) -> list[dict[str, str]]:
        """Get the current context window for a session."""
        state = self.get_session(thread_id)
        return state.context_window if state else []


# ---------------------------------------------------------------------------
# 3. SEMANTIC MEMORY (Vector Embeddings with pgvector)
# ---------------------------------------------------------------------------

class SemanticMemory:
    """
    Semantic memory for RAG using PostgreSQL with pgvector extension.
    
    Stores:
      - Incident document chunks with embeddings
      - Metadata for filtering (severity, service, date range)
    
    Uses pgvector for efficient similarity search (HNSW index recommended).
    """
    
    def __init__(
        self,
        embedder: Embeddings,
        connection_string: str = DATABASE_URL,
        collection_name: str = "incident_chunks",
    ):
        self.embedder = embedder
        self.collection_name = collection_name
        
        # Initialize pgvector store
        self._store = pgvector.PGVector(
            connection_string=connection_string,
            embedding_function=embedder,
            collection_name=collection_name,
            pre_delete_collection=False,  # Don't drop existing data
        )
    
    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Add documents to semantic memory."""
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        docs = [
            Document(page_content=text, metadata=metadata)
            for text, metadata in zip(texts, metadatas)
        ]
        
        return self._store.add_documents(docs)
    
    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Search semantic memory for relevant documents."""
        return self._store.similarity_search_with_relevance_scores(
            query=query,
            k=k,
            filter=filter_metadata,
        )
    
    def get_by_id(self, document_id: str) -> Document | None:
        """Retrieve a document by its ID."""
        # pgvector stores IDs as UUIDs
        results = self._store.similarity_search_by_vector_with_relevance_scores(
            embedding=self.embedder.embed_query("dummy"),
            k=1,
            filter={"id": document_id},
        )
        if results:
            return results[0][0]
        return None
    
    def delete_by_id(self, document_id: str) -> bool:
        """Delete a document by its ID."""
        # This requires custom SQL since pgvector doesn't expose delete by ID directly
        # Implementation would depend on your specific schema
        raise NotImplementedError("Delete by ID requires custom SQL")


# ---------------------------------------------------------------------------
# 4. EPILOGICAL MEMORY (Structured Incident Records)
# ---------------------------------------------------------------------------

class EpisodicMemory:
    """
    Long-term storage of structured incident records in PostgreSQL.
    
    Schema:
      - incident_id (PK)
      - title, severity, service
      - root_cause, fix, lessons_learned
      - timestamps (start, end, discovered)
      - tags, metadata
    
    Used for:
      - Historical incident lookup
      - Postmortem analysis
      - Training data for semantic memory
    """
    
    def __init__(self, connection_string: str = DATABASE_URL):
        self.connection_string = connection_string
        self._ensure_schema()
    
    def _ensure_schema(self) -> None:
        """Ensure incident table exists."""
        import psycopg
        
        with psycopg.connect(self.connection_string) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id VARCHAR(50) PRIMARY KEY,
                    title TEXT NOT NULL,
                    severity VARCHAR(10) NOT NULL CHECK (severity IN ('SEV-1', 'SEV-2', 'SEV-3', 'SEV-4')),
                    service VARCHAR(100) NOT NULL,
                    root_cause TEXT,
                    fix TEXT,
                    lessons_learned TEXT,
                    start_time TIMESTAMPTZ,
                    end_time TIMESTAMPTZ,
                    discovered_at TIMESTAMPTZ DEFAULT NOW(),
                    tags JSONB,
                    metadata JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_incidents_service ON incidents(service)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_incidents_severity ON incidents(severity)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_incidents_tags ON incidents USING GIN(tags)
            """)
            conn.commit()
    
    def add_incident(self, incident: dict[str, Any]) -> str:
        """Add a new incident record."""
        import psycopg
        
        incident_id = incident.get("incident_id") or f"INC-{uuid.uuid4().hex[:8].upper()}"
        
        with psycopg.connect(self.connection_string) as conn:
            conn.execute("""
                INSERT INTO incidents 
                (incident_id, title, severity, service, root_cause, fix, 
                 lessons_learned, start_time, end_time, tags, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (incident_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    root_cause = EXCLUDED.root_cause,
                    fix = EXCLUDED.fix,
                    lessons_learned = EXCLUDED.lessons_learned,
                    updated_at = NOW()
                RETURNING incident_id
            """, (
                incident_id,
                incident.get("title"),
                incident.get("severity", "SEV-3"),
                incident.get("service"),
                incident.get("root_cause"),
                incident.get("fix"),
                incident.get("lessons_learned"),
                incident.get("start_time"),
                incident.get("end_time"),
                json.dumps(incident.get("tags", [])),
                json.dumps(incident.get("metadata", {})),
            ))
            conn.commit()
        
        return incident_id
    
    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        """Retrieve an incident by ID."""
        import psycopg
        
        with psycopg.connect(self.connection_string) as conn:
            conn.row_factory = psycopg.rows.dict_row
            cur = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = %s",
                (incident_id.upper(),),
            )
            return cur.fetchone()
    
    def search_incidents(
        self,
        service: str | None = None,
        severity: str | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search incidents by criteria."""
        import psycopg
        
        query = "SELECT * FROM incidents WHERE 1=1"
        params: list[Any] = []
        
        if service:
            query += " AND service = %s"
            params.append(service)
        if severity:
            query += " AND severity = %s"
            params.append(severity)
        if tags:
            query += " AND tags ?| array[%s]" + ", ".join(["%s"] * len(tags))
            params.extend(tags)
        
        query += " ORDER BY discovered_at DESC LIMIT %s"
        params.append(limit)
        
        with psycopg.connect(self.connection_string) as conn:
            conn.row_factory = psycopg.rows.dict_row
            cur = conn.execute(query, params)
            return cur.fetchall()
    
    def get_lessons_learned(self) -> list[dict[str, str]]:
        """Get all lessons learned across incidents."""
        import psycopg
        
        with psycopg.connect(self.connection_string) as conn:
            conn.row_factory = psycopg.rows.dict_row
            cur = conn.execute(
                "SELECT incident_id, lessons_learned FROM incidents WHERE lessons_learned IS NOT NULL"
            )
            return cur.fetchall()


# ---------------------------------------------------------------------------
# 5. PROCEDURAL MEMORY (Agent Skills & Runbooks)
# ---------------------------------------------------------------------------

class ProceduralMemory:
    """
    Short-term cache for agent skills and runbooks using Redis.
    
    Stores:
      - Agent capability registry
      - Runbook definitions (steps, keywords, conditions)
      - Decision rules for task routing
    
    Redis key patterns:
      - procedural:agent:{agent_name}
      - procedural:runbook:{runbook_id}
    """
    
    def __init__(self, redis_client: redis.Redis):
        self._redis = redis_client
    
    def _agent_key(self, agent_name: str) -> str:
        return f"procedural:agent:{agent_name}"
    
    def _runbook_key(self, runbook_id: str) -> str:
        return f"procedural:runbook:{runbook_id}"
    
    def register_agent_skill(
        self,
        agent_name: str,
        skill_name: str,
        description: str,
        parameters: list[dict[str, Any]],
    ) -> bool:
        """Register an agent skill in Redis."""
        key = self._agent_key(agent_name)
        skill = {
            "skill_name": skill_name,
            "description": description,
            "parameters": parameters,
            "registered_at": datetime.now().isoformat(),
        }
        return bool(self._redis.hset(key, skill_name, json.dumps(skill)))
    
    def get_agent_skills(self, agent_name: str) -> list[dict[str, Any]]:
        """Get all skills registered for an agent."""
        key = self._agent_key(agent_name)
        skills = self._redis.hgetall(key)
        return [
            json.loads(skill_data)
            for skill_data in skills.values()
        ] if skills else []
    
    def save_runbook(self, runbook_id: str, runbook: dict[str, Any]) -> bool:
        """Save a runbook to Redis with 1-hour TTL."""
        key = self._runbook_key(runbook_id)
        runbook["updated_at"] = datetime.now().isoformat()
        return bool(self._redis.setex(
            key,
            3600,  # 1 hour TTL
            json.dumps(runbook),
        ))
    
    def get_runbook(self, runbook_id: str) -> dict[str, Any] | None:
        """Retrieve a runbook by ID."""
        key = self._runbook_key(runbook_id)
        data = self._redis.get(key)
        if data:
            return json.loads(data)
        return None
    
    def search_runbooks(self, keywords: list[str]) -> list[dict[str, Any]]:
        """Search runbooks by keywords."""
        # In production, use RedisSearch for full-text search
        # For now, scan all runbooks
        runbooks = []
        cursor = "0"
        while True:
            cursor, keys = self._redis.scan(cursor, match="procedural:runbook:*", count=100)
            if keys:
                for key in keys:
                    data = self._redis.get(key)
                    if data:
                        runbook = json.loads(data)
                        runbook_keywords = runbook.get("keywords", [])
                        if any(kw.lower() in " ".join(keywords).lower() for kw in runbook_keywords):
                            runbooks.append(runbook)
            if cursor == "0":
                break
        return runbooks


# ---------------------------------------------------------------------------
# 6. LONG-TERM MEMORY (Analytics & Historical Data)
# ---------------------------------------------------------------------------

class LongTermMemory:
    """
    Long-term storage for incident analytics and historical data.
    
    Schema:
      - incident_aggregates: daily/weekly/monthly incident counts
      - service_reliability: MTBF, MTTR by service
      - trend_analysis: seasonal patterns, growth trends
    
    Used for:
      - Reliability reporting
      - Alert tuning
      - Capacity planning
    """
    
    def __init__(self, connection_string: str = DATABASE_URL):
        self.connection_string = connection_string
        self._ensure_schema()
    
    def _ensure_schema(self) -> None:
        """Ensure analytics tables exist."""
        import psycopg
        
        with psycopg.connect(self.connection_string) as conn:
            # Daily incident aggregates
            conn.execute("""
                CREATE TABLE IF NOT EXISTS incident_daily_aggregates (
                    date DATE PRIMARY KEY,
                    total_incidents INT NOT NULL,
                    sev1_count INT DEFAULT 0,
                    sev2_count INT DEFAULT 0,
                    sev3_count INT DEFAULT 0,
                    sev4_count INT DEFAULT 0,
                    services_affected JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)
            
            # Service reliability metrics
            conn.execute("""
                CREATE TABLE IF NOT EXISTS service_reliability (
                    service VARCHAR(100) NOT NULL,
                    date DATE NOT NULL,
                    incident_count INT DEFAULT 0,
                    total downtime_minutes INT DEFAULT 0,
                    mtbf_hours FLOAT DEFAULT 0,
                    mttr_minutes FLOAT DEFAULT 0,
                    PRIMARY KEY (service, date)
                )
            """)
            
            conn.commit()
    
    def update_daily_aggregates(self, date: datetime | None = None) -> dict[str, int]:
        """Update daily incident aggregates."""
        import psycopg
        
        date = date or datetime.now().date()
        
        with psycopg.connect(self.connection_string) as conn:
            cur = conn.execute("""
                SELECT 
                    COUNT(*) as total,
                    COUNT(*) FILTER (WHERE severity = 'SEV-1') as sev1,
                    COUNT(*) FILTER (WHERE severity = 'SEV-2') as sev2,
                    COUNT(*) FILTER (WHERE severity = 'SEV-3') as sev3,
                    COUNT(*) FILTER (WHERE severity = 'SEV-4') as sev4,
                    JSONB_AGG(DISTINCT service) as services
                FROM incidents
                WHERE DATE(discovered_at) = %s
            """, (date,))
            row = cur.fetchone()
            
            if row[0] > 0:  # Only update if there are incidents
                conn.execute("""
                    INSERT INTO incident_daily_aggregates 
                    (date, total_incidents, sev1_count, sev2_count, sev3_count, sev4_count, services_affected)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (date) DO UPDATE SET
                        total_incidents = EXCLUDED.total_incidents,
                        sev1_count = EXCLUDED.sev1_count,
                        sev2_count = EXCLUDED.sev2_count,
                        sev3_count = EXCLUDED.sev3_count,
                        sev4_count = EXCLUDED.sev4_count,
                        services_affected = EXCLUDED.services_affected
                """, (
                    date, row[0], row[1] or 0, row[2] or 0, row[3] or 0, row[4] or 0,
                    json.dumps(row[5] or [])
                ))
                conn.commit()
            
            return {
                "total": row[0] or 0,
                "sev1": row[1] or 0,
                "sev2": row[2] or 0,
                "sev3": row[3] or 0,
                "sev4": row[4] or 0,
            }
    
    def get_service_reliability(self, service: str, days: int = 30) -> list[dict[str, Any]]:
        """Get reliability metrics for a service over time."""
        import psycopg
        
        with psycopg.connect(self.connection_string) as conn:
            conn.row_factory = psycopg.rows.dict_row
            cur = conn.execute("""
                SELECT 
                    date,
                    incident_count,
                    mtbf_hours,
                    mttr_minutes
                FROM service_reliability
                WHERE service = %s
                AND date >= CURRENT_DATE - INTERVAL '%s days'
                ORDER BY date DESC
            """, (service, days))
            return cur.fetchall()


# ---------------------------------------------------------------------------
# 7. MEMORY ORCHESTRATOR
# ---------------------------------------------------------------------------

class MemoryOrchestrator:
    """
    Unified interface to all memory types.
    
    Manages the interaction between different memory systems:
      - Routes queries to appropriate memory type
      - Maintains consistency between systems
      - Handles data flow (e.g., new incidents → semantic memory)
    """
    
    def __init__(
        self,
        redis_client: redis.Redis,
        embedder: Embeddings,
    ):
        self.session_memory = SessionMemory(redis_client)
        self.semantic_memory = SemanticMemory(embedder)
        self.episodic_memory = EpisodicMemory()
        self.procedural_memory = ProceduralMemory(redis_client)
        self.long_term_memory = LongTermMemory()
        
        # Seed procedural memory with sample runbooks
        self._seed_runbooks()
    
    def _seed_runbooks(self) -> None:
        """Seed sample runbooks from distributed_agents/shared.py."""
        from incident_intelligence.learn.distributed_agents.shared import RUNBOOKS
        
        for runbook_id, runbook in RUNBOOKS.items():
            self.procedural_memory.save_runbook(runbook_id, runbook)
    
    def handle_query(self, query: str, thread_id: str) -> dict[str, Any]:
        """
        Process a user query using appropriate memory types.
        
        Flow:
          1. Check session memory for context
          2. Search semantic memory for similar incidents
          3. Search episodic memory for structured records
          4. Search procedural memory for runbooks
          5. Update session memory with new context
        """
        # Get session context
        session = self.session_memory.get_session(thread_id)
        context = session.context_window if session else []
        
        # Semantic search
        semantic_results = self.semantic_memory.search(query, k=3)
        
        # Episodic search (if query contains incident ID pattern)
        import re
        incident_ids = re.findall(r'INC-\d+', query, re.IGNORECASE)
        episodic_results = []
        for inc_id in incident_ids:
            incident = self.episodic_memory.get_incident(inc_id)
            if incident:
                episodic_results.append(incident)
        
        # Procedural search (runbooks)
        procedural_results = []
        keywords = query.lower().split()
        procedural_results = self.procedural_memory.search_runbooks(keywords)
        
        # Update session context
        new_context = {
            "query": query,
            "semantic_matches": len(semantic_results),
            "episodic_matches": len(episodic_results),
            "procedural_matches": len(procedural_results),
        }
        if session:
            self.session_memory.update_session(
                thread_id,
                messages=[{"role": "user", "content": query}],
                context_window=[new_context],
            )
        
        return {
            "semantic": [
                {
                    "document": doc.page_content,
                    "score": score,
                    "metadata": doc.metadata,
                }
                for doc, score in semantic_results
            ],
            "episodic": episodic_results,
            "procedural": procedural_results,
            "context": new_context,
        }
    
    def ingest_incident_for_memory(self, incident: dict[str, Any]) -> dict[str, Any]:
        """
        Ingest a new incident into all memory systems.
        
        Updates:
          - Episodic memory (structured record)
          - Semantic memory (embeddings for RAG)
          - Long-term memory (analytics)
        """
        # 1. Store in episodic memory
        incident_id = self.episodic_memory.add_incident(incident)
        
        # 2. Create semantic embeddings
        chunk_text = f"""
Incident: {incident.get("title")}
Service: {incident.get("service")}
Severity: {incident.get("severity")}
Root Cause: {incident.get("root_cause")}
Fix: {incident.get("fix")}
Lessons: {incident.get("lessons_learned")}
"""
        
        self.semantic_memory.add_documents(
            texts=[chunk_text],
            metadatas=[{"incident_id": incident_id, "type": "incident"}],
        )
        
        # 3. Update long-term analytics
        self.long_term_memory.update_daily_aggregates()
        
        return {"incident_id": incident_id, "status": "ingested"}


# ---------------------------------------------------------------------------
# 8. DEMO / USAGE EXAMPLES
# ---------------------------------------------------------------------------

def demo_session_memory(redis_client: redis.Redis) -> None:
    """Demo session memory (short-term conversation state)."""
    print("\n" + "="*60)
    print("SESSION MEMORY DEMO")
    print("="*60)
    
    memory = SessionMemory(redis_client)
    
    # Create session
    thread_id = "demo-thread-1"
    session = memory.create_session(thread_id=thread_id, user_id="engineer-1")
    print(f"Created session: {thread_id}")
    print(f"Messages: {len(session.messages)}")
    
    # Update session
    session = memory.update_session(
        thread_id,
        messages=[{"role": "user", "content": "What happened in INC-1001?"}],
        current_task="investigate_incident",
    )
    print(f"Updated session. Current task: {session.current_task}")
    
    # Retrieve session
    retrieved = memory.get_session(thread_id)
    print(f"Retrieved session. Messages: {len(retrieved.messages)}")
    
    # Get task history
    history = memory.get_task_history(thread_id)
    print(f"Task history: {history}")


def demo_episodic_memory() -> None:
    """Demo episodic memory (structured incident records)."""
    print("\n" + "="*60)
    print("EPISODIC MEMORY DEMO")
    print("="*60)
    
    memory = EpisodicMemory()
    
    # Add sample incident
    incident = {
        "incident_id": "INC-TEST-001",
        "title": "Test incident for memory system",
        "severity": "SEV-3",
        "service": "test-service",
        "root_cause": "Memory leak in cache layer",
        "fix": "Added memory limits and eviction policy",
        "lessons_learned": "Always test cache configurations in staging",
        "start_time": datetime.now() - timedelta(hours=1),
        "end_time": datetime.now(),
        "tags": ["cache", "memory", "leak"],
    }
    
    incident_id = memory.add_incident(incident)
    print(f"Added incident: {incident_id}")
    
    # Retrieve incident
    retrieved = memory.get_incident(incident_id)
    print(f"Retrieved incident: {retrieved['title']}")
    
    # Search incidents
    results = memory.search_incidents(service="test-service")
    print(f"Search results for test-service: {len(results)}")


def demo_semantic_memory() -> None:
    """Demo semantic memory (vector embeddings)."""
    print("\n" + "="*60)
    print("SEMANTIC MEMORY DEMO")
    print("="*60)
    
    embedder = Embedder()
    memory = SemanticMemory(embedder)
    
    # Add sample documents
    texts = [
        "HikariCP connection pool exhaustion caused by unindexed PostgreSQL query",
        "Redis cache stampede after TTL expiry under high read load",
        "Kafka consumer lag during rebalance storm",
    ]
    
    ids = memory.add_documents(
        texts=texts,
        metadatas=[
            {"type": "incidents", "source": "demo"},
            {"type": "incidents", "source": "demo"},
            {"type": "incidents", "source": "demo"},
        ],
    )
    print(f"Added {len(ids)} documents to semantic memory")
    
    # Search
    results = memory.search("database connection issues", k=2)
    print(f"\nSearch results for 'database connection issues':")
    for doc, score in results:
        print(f"  [{score:.3f}] {doc.page_content}")


def demo_procedural_memory(redis_client: redis.Redis) -> None:
    """Demo procedural memory (agent skills & runbooks)."""
    print("\n" + "="*60)
    print("PROCEDURAL MEMORY DEMO")
    print("="*60)
    
    memory = ProceduralMemory(redis_client)
    
    # Get runbooks
    runbooks = memory.search_runbooks(["redis", "cache", "stampede"])
    print(f"Found {len(runbooks)} runbooks matching Redis/cache/stampede")
    
    if runbooks:
        print(f"Runbook: {runbooks[0]['title']}")
        print(f"Steps: {len(runbooks[0]['steps'])}")


def demo_long_term_memory() -> None:
    """Demo long-term memory (analytics)."""
    print("\n" + "="*60)
    print("LONG-TERM MEMORY DEMO")
    print("="*60)
    
    memory = LongTermMemory()
    
    # Update daily aggregates
    aggregates = memory.update_daily_aggregates()
    print(f"Daily aggregates: {aggregates}")
    
    # Get service reliability
    reliability = memory.get_service_reliability("test-service", days=7)
    print(f"Service reliability data points: {len(reliability)}")


def demo_orchestrator() -> None:
    """Demo the memory orchestrator."""
    print("\n" + "="*60)
    print("MEMORY ORCHESTRATOR DEMO")
    print("="*60)
    
    redis_client = get_redis_client()
    embedder = Embedder()
    orchestrator = MemoryOrchestrator(redis_client, embedder)
    
    # Handle a query
    result = orchestrator.handle_query(
        query="What happened in INC-1001?",
        thread_id="orchestrator-test-1",
    )
    
    print(f"Query: 'What happened in INC-1001?'")
    print(f"Semantic matches: {len(result['semantic'])}")
    print(f"Episodic matches: {len(result['episodic'])}")
    print(f"Procedural matches: {len(result['procedural'])}")
    
    # Ingest a new incident
    incident = {
        "incident_id": "INC-ORCH-001",
        "title": "Orchestrator test incident",
        "severity": "SEV-4",
        "service": "orchestration-test",
        "root_cause": "Test root cause",
        "fix": "Test fix",
        "lessons_learned": "Test lessons",
    }
    
    ingestion_result = orchestrator.ingest_incident_for_memory(incident)
    print(f"\nIngested incident: {ingestion_result}")


def main() -> None:
    """Run all demos."""
    print("\n" + "="*60)
    print("MULTI-TYPE MEMORY SYSTEM FOR INCIDENT INTELLIGENCE")
    print("="*60)
    
    # Initialize Redis
    redis_client = get_redis_client()
    
    # Run demos
    demo_session_memory(redis_client)
    demo_episodic_memory()
    demo_semantic_memory()
    demo_procedural_memory(redis_client)
    demo_long_term_memory()
    demo_orchestrator()
    
    print("\n" + "="*60)
    print("ALL DEMOS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
