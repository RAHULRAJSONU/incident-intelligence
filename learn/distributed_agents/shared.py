"""
shared.py — LangGraph state contract for the distributed multi-agent system.

Every node in the graph reads from and writes to IncidentState.
No HTTP, no ports, no Pydantic wire envelopes needed here — LangGraph
passes the state dict directly between nodes in the same process.

LangGraph key concepts used:
  TypedDict         — the state schema; LangGraph validates keys against it.
  Annotated + add   — a reducer: instead of overwriting a list field, each
                      node's output is *appended* to the existing list.
                      Required for fan-out nodes that all write to the same key.
"""
from __future__ import annotations

from typing import Annotated, Any
from typing_extensions import TypedDict
import operator


# ---------------------------------------------------------------------------
# GRAPH STATE
# ---------------------------------------------------------------------------
# Every field that multiple parallel nodes write to must use a reducer.
# operator.add works for lists: ["a"] + ["b"] → ["a", "b"].
# Fields written by exactly one node use plain types (no reducer needed).

class IncidentState(TypedDict):
    # ── input ────────────────────────────────────────────────────────────
    query:            str                        # original user question
    user_id:          str                        # for audit / rate-limiting
    force_task_type:  str                        # optional: skip triage

    # ── triage output ────────────────────────────────────────────────────
    task_type:        str                        # root_cause | remediation | runbook | statistics

    # ── specialist outputs ───────────────────────────────────────────────
    # Annotated with operator.add so parallel Send branches can each append
    # their result without overwriting the other branch.
    specialist_results: Annotated[list[dict[str, Any]], operator.add]

    # ── metadata ─────────────────────────────────────────────────────────
    errors:           Annotated[list[str], operator.add]
    correlation_id:   str


# ---------------------------------------------------------------------------
# KNOWLEDGE BASES (shared between agents and tests)
# ---------------------------------------------------------------------------

ROOTCAUSE_KNOWLEDGE = """
INC-1001 SEV-1: v4.18.2 added an unindexed JPA query on customer_sessions
(18.4 M rows). No composite B-tree index on (tenant_uuid, session_state).
Slow queries held HikariCP connections open → pool exhausted (30 conn/pod).
Resilience4j retries (5×, no jitter) amplified load 4.6×.
Kubernetes readiness probes coupled to DB → healthy pods marked NotReady.
Duration: 46 min (14:18–15:04 UTC, Sep 12 2026). Service: customer-api.

INC-1002 SEV-2: Kafka partition increase (12→48) without coordinating
consumer group session timeouts. Rebalance storm → consumer lag →
duplicate fulfillment events on 340 orders. Duration: 2 hours.

INC-1003 SEV-2: Bulk TTL expiry at the same second → thundering-herd
read spike on auth-service Redis cluster. Duration: 35 min.
"""

REMEDIATION_KNOWLEDGE = """
INC-1001 fixes applied:
  - Rolled back customer-api to v4.18.1
  - pg_terminate_backend on long-running queries (RB-2001)
  - Added composite index idx_customer_sessions_tenant_state concurrently
  - Decoupled readiness probes from PostgreSQL health checks (ADR-3002)
  - Capped edge-gateway Resilience4j retries at 2 with exponential backoff + jitter
  - Enforced canary rollback gates on HikariCP pending connections (PRD-4001)

INC-1002 fixes applied:
  - Increased session.timeout.ms to 45000
  - Reduced max.poll.records to 100
  - Added idempotency key on fulfillment events
  - Coordinated partition changes with consumer group session timeouts

INC-1003 fixes applied:
  - Added ±10% jitter to all Redis TTL values
  - Implemented probabilistic early expiration (PER algorithm)
"""

RUNBOOKS: dict[str, dict] = {
    "RB-2001": {
        "title":    "HikariCP Connection Pool Exhaustion",
        "keywords": ["hikaricp", "pool", "connection", "jdbc", "database"],
        "steps": [
            "1. Run pg_terminate_backend on long-running queries: "
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE state='active' AND duration > interval '30 seconds'",
            "2. Temporarily reduce maximumPoolSize in HikariCP config to 10",
            "3. kubectl rollout undo deployment/customer-api --to-revision=<prev>",
            "4. Watch metric: hikaricp_connections_pending should drop to 0",
            "5. After stability: add missing index concurrently, then re-deploy",
        ],
    },
    "RB-2002": {
        "title":    "Kafka Consumer Group Lag",
        "keywords": ["kafka", "consumer", "lag", "rebalance", "partition"],
        "steps": [
            "1. Check consumer group lag: kafka-consumer-groups.sh --describe --group <group>",
            "2. Increase session.timeout.ms to 45000 and heartbeat.interval.ms to 15000",
            "3. Reduce max.poll.records to 100 to shorten poll interval",
            "4. If rebalance storm: restart consumer pods one at a time",
            "5. Verify idempotency key is present on all produced events",
        ],
    },
    "RB-2003": {
        "title":    "Redis Cache Stampede",
        "keywords": ["redis", "cache", "stampede", "ttl", "thundering"],
        "steps": [
            "1. Identify expiring key patterns: redis-cli --scan --pattern 'prefix:*'",
            "2. Stagger TTLs: add random jitter ±10% to all SET commands",
            "3. Enable probabilistic early expiration (PER) on hot keys",
            "4. Temporarily increase Redis max memory to absorb burst reads",
            "5. Monitor cache hit rate: should return above 90% within 5 min",
        ],
    },
}
