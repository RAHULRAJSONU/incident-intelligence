"""
Memory System 03 — Unified Memory Orchestrator
================================================
Combines SessionMemory, SemanticMemory, EpisodicMemory, ProceduralMemory,
and LongTermMemory under one query & ingestion orchestrator.

Run: uv run python -m learn.memory_system.03_memory_orchestrator --mock
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import load_sibling_module, print_primm_header
from learn.distributed_agents.shared import RUNBOOKS

_m01 = load_sibling_module(__file__, "learn_mem_01", "01_session_and_procedural.py")
_m02 = load_sibling_module(__file__, "learn_mem_02", "02_semantic_and_episodic.py")

get_redis_client = _m01.get_redis_client
SessionMemory = _m01.SessionMemory
ProceduralMemory = _m01.ProceduralMemory
SemanticMemory = _m02.SemanticMemory
EpisodicMemory = _m02.EpisodicMemory
LongTermMemory = _m02.LongTermMemory


class MemoryOrchestrator:
    """Routes incident queries and new postmortem ingestion across all 5 memory stores."""

    def __init__(self, redis_client: Any) -> None:
        self.session_memory = SessionMemory(redis_client)
        self.procedural_memory = ProceduralMemory(redis_client)
        self.semantic_memory = SemanticMemory()
        self.episodic_memory = EpisodicMemory()
        self.long_term_memory = LongTermMemory(self.episodic_memory)
        self._seed_runbooks()

    def _seed_runbooks(self) -> None:
        for runbook_id, runbook in RUNBOOKS.items():
            self.procedural_memory.save_runbook(runbook_id, runbook)

    def ingest_incident(self, incident: dict[str, Any]) -> dict[str, Any]:
        """Fan out a structured incident into episodic, semantic, and analytics memory."""
        incident_id = self.episodic_memory.add_incident(incident)
        chunk = (
            f"{incident_id} {incident.get('severity', '')}: {incident.get('title', '')}. "
            f"Service: {incident.get('service', '')}. Cause: {incident.get('root_cause', '')}. "
            f"Fix: {incident.get('fix', '')}."
        )
        self.semantic_memory.add_documents(
            texts=[chunk],
            metadatas=[{"incident_id": incident_id, "type": "incident"}],
        )
        return {"incident_id": incident_id, "aggregates": self.long_term_memory.compute_daily_aggregates()}

    def handle_query(self, query: str, thread_id: str) -> dict[str, Any]:
        """Execute coordinated lookup across semantic, episodic, procedural, and session memory."""
        session = self.session_memory.get_session(thread_id)
        if session is None:
            session = self.session_memory.create_session(thread_id=thread_id, user_id="sre")

        semantic_results = self.semantic_memory.search(query, k=3)
        incident_ids = re.findall(r"INC-\d+", query, re.IGNORECASE)
        episodic_results = [
            inc for inc_id in incident_ids if (inc := self.episodic_memory.get_incident(inc_id)) is not None
        ]
        procedural_results = self.procedural_memory.search_runbooks(query.lower().split())

        summary = {
            "query": query,
            "semantic_matches": len(semantic_results),
            "episodic_matches": len(episodic_results),
            "procedural_matches": len(procedural_results),
        }
        self.session_memory.update_session(
            thread_id,
            messages=[{"role": "user", "content": query}],
            context_window=[summary],
        )
        return {
            "semantic": [{"doc": d.page_content, "score": s} for d, s in semantic_results],
            "episodic": episodic_results,
            "procedural": procedural_results,
            "summary": summary,
        }


def run_demo() -> None:
    orch = MemoryOrchestrator(get_redis_client(mock=True))
    orch.ingest_incident(
        {
            "incident_id": "INC-1001",
            "title": "HikariCP exhaustion on customer-api",
            "severity": "SEV-1",
            "service": "customer-api",
            "root_cause": "Unindexed JPA query on customer_sessions",
            "fix": "Rollback + composite index",
        }
    )
    res = orch.handle_query("What happened in INC-1001 and how do I mitigate hikaricp?", "thread-42")
    print("Query result summary:", res["summary"])
    print("Top semantic hit:", res["semantic"][0]["doc"][:80])
    print("Episodic hit:", res["episodic"][0]["incident_id"], res["episodic"][0]["severity"])
    print("Procedural hits:", [r["title"] for r in res["procedural"]])


if __name__ == "__main__":
    print_primm_header(
        title="Memory System 03 — Unified MemoryOrchestrator",
        subgoals=[
            "Ingest new postmortems simultaneously into Episodic + Semantic + LongTerm stores",
            "Route explicit INC-xxxx mentions to EpisodicMemory & concepts to SemanticMemory",
            "Persist query telemetry back into SessionMemory for multi-turn continuity",
        ],
        predict_questions=[
            "For 'What happened in INC-1001?', which memory gives exact fields vs related context?",
            "Why does ingest_incident() update EpisodicMemory and SemanticMemory together?",
        ],
    )
    run_demo()
