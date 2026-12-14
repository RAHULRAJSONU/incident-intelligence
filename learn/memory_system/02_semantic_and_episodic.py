"""
Memory System 02 — Semantic, Episodic & Long-Term Analytics Memory
==================================================================
Covers durable PostgreSQL-style stores with deterministic offline fallbacks:
  1. SemanticMemory   — vector similarity over incident chunks
  2. EpisodicMemory   — structured incident records (fix SQL/schema bugs from monolith)
  3. LongTermMemory   — daily aggregates & service reliability metrics

Run: uv run python -m learn.memory_system.02_semantic_and_episodic --mock
"""
from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import deterministic_embed_texts, is_mock_mode, print_primm_header

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/incident_rag",
)


class SemanticMemory:
    """Vector memory using deterministic hash embeddings offline or pgvector in prod."""

    def __init__(self, embed_fn: Any = None, collection_name: str = "incident_chunks") -> None:
        self.collection_name = collection_name
        self._embed_fn = embed_fn or deterministic_embed_texts
        self._docs: list[Document] = []
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None

    def add_documents(self, texts: list[str], metadatas: list[dict[str, Any]] | None = None) -> list[str]:
        metadatas = metadatas or [{} for _ in texts]
        new_ids = [f"doc-{uuid.uuid4().hex[:8]}" for _ in texts]
        for doc_id, text, meta in zip(new_ids, texts, metadatas):
            self._docs.append(Document(page_content=text, metadata={**meta, "id": doc_id}))
            self._ids.append(doc_id)
        all_texts = [d.page_content for d in self._docs]
        self._matrix = self._embed_fn(all_texts)
        return new_ids

    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        if self._matrix is None or not self._docs:
            return []
        q_vec = self._embed_fn([query])[0]
        scored: list[tuple[Document, float]] = []
        for idx, doc in enumerate(self._docs):
            if filter_metadata and any(doc.metadata.get(fk) != fv for fk, fv in filter_metadata.items()):
                continue
            sim = float(np.dot(q_vec, self._matrix[idx]))
            scored.append((doc, round(sim, 4)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


class EpisodicMemory:
    """Structured incident postmortem records (offline dict store matching Postgres schema)."""

    SCHEMA_SQL = """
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
        metadata JSONB
    );
    """

    def __init__(self, connection_string: str = DATABASE_URL) -> None:
        self.connection_string = connection_string
        self._records: dict[str, dict[str, Any]] = {}

    def add_incident(self, incident: dict[str, Any]) -> str:
        incident_id = (incident.get("incident_id") or f"INC-{uuid.uuid4().hex[:8]}").upper()
        record = {
            **incident,
            "incident_id": incident_id,
            "severity": incident.get("severity", "SEV-3"),
            "tags": list(incident.get("tags", [])),
            "discovered_at": incident.get("discovered_at") or datetime.now(),
        }
        self._records[incident_id] = record
        return incident_id

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        return self._records.get(incident_id.upper())

    def search_incidents(
        self,
        service: str | None = None,
        severity: str | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        matches = []
        for rec in self._records.values():
            if service and rec.get("service") != service:
                continue
            if severity and rec.get("severity") != severity:
                continue
            if tags and not any(t in rec.get("tags", []) for t in tags):
                continue
            matches.append(rec)
        matches.sort(key=lambda r: r["discovered_at"], reverse=True)
        return matches[:limit]


class LongTermMemory:
    """Daily aggregates & service reliability stats (fixes `total_downtime_minutes` schema)."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS service_reliability (
        service VARCHAR(100) NOT NULL,
        date DATE NOT NULL,
        incident_count INT DEFAULT 0,
        total_downtime_minutes INT DEFAULT 0,
        mtbf_hours FLOAT DEFAULT 0,
        mttr_minutes FLOAT DEFAULT 0,
        PRIMARY KEY (service, date)
    );
    """

    def __init__(self, episodic: EpisodicMemory) -> None:
        self._episodic = episodic

    def compute_daily_aggregates(self) -> dict[str, int]:
        records = list(self._episodic._records.values())
        return {
            "total": len(records),
            "sev1": sum(1 for r in records if r.get("severity") == "SEV-1"),
            "sev2": sum(1 for r in records if r.get("severity") == "SEV-2"),
            "sev3": sum(1 for r in records if r.get("severity") == "SEV-3"),
        }


def run_demo() -> None:
    sem = SemanticMemory()
    sem.add_documents(
        [
            "HikariCP connection pool exhaustion caused by unindexed PostgreSQL query",
            "Redis cache stampede after bulk TTL expiry",
            "Kafka consumer lag during rebalance storm",
        ],
        metadatas=[{"id": "INC-1001"}, {"id": "INC-1003"}, {"id": "INC-1002"}],
    )
    hits = sem.search("database connection issues", k=2)
    print("SemanticMemory top-2:")
    for doc, score in hits:
        print(f"  [{score:.3f}] {doc.page_content}")

    ep = EpisodicMemory()
    ep.add_incident(
        {
            "incident_id": "INC-1001",
            "title": "Customer API latency spike",
            "severity": "SEV-1",
            "service": "customer-api",
            "root_cause": "Unindexed JPA query on customer_sessions",
            "fix": "Composite index + rollback",
            "start_time": datetime.now() - timedelta(hours=1),
            "tags": ["hikaricp", "postgres"],
        }
    )
    ltm = LongTermMemory(ep)
    print("EpisodicMemory INC-1001:", ep.get_incident("INC-1001")["title"])
    print("LongTermMemory aggregates:", ltm.compute_daily_aggregates())


if __name__ == "__main__":
    print_primm_header(
        title="Memory System 02 — Semantic, Episodic & Long-Term Memory",
        subgoals=[
            "Embed & search incident passages semantically with metadata filters",
            "Persist structured postmortem records in EpisodicMemory",
            "Roll up incident counts & MTTR analytics into LongTermMemory",
        ],
        predict_questions=[
            "When should an agent query EpisodicMemory by primary key vs SemanticMemory by vector?",
            "Why separate operational analytics (LongTermMemory) from raw chunk embeddings?",
        ],
    )
    run_demo()
