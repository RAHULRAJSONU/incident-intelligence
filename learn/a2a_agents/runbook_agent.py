"""
Runbook Agent — port 9104   (real A2A server, no LLM)
Demonstrates that an A2A agent doesn't need to call an LLM — it just needs
to implement the AgentExecutor contract and return results through event_queue.
"""
from __future__ import annotations

from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.types import (
    AgentCapabilities, AgentCard, AgentInterface, AgentSkill,
    Task, TaskState, TaskStatus, TaskStatusUpdateEvent,
)

from .shared import PORTS, base_url
from .triage_agent import _extract_text, _text_message, Role

CARD = AgentCard(
    name        = "Runbook Specialist",
    description = "Returns numbered runbook steps for known incident patterns. No LLM — pure lookup.",
    version     = "1.0.0",
    skills      = [
        AgentSkill(
            id          = "runbook",
            name        = "Return runbook",
            description = "Returns the matching runbook for a described problem",
            tags        = ["runbook", "procedure", "recovery", "sre"],
            examples    = ["HikariCP recovery steps", "Kafka consumer lag runbook"],
        )
    ],
    supported_interfaces = [
        AgentInterface(url=f"{base_url('runbook')}/", protocol_binding="HTTP+JSON", protocol_version="1.0"),
    ],
    capabilities = AgentCapabilities(streaming=False),
    default_input_modes  = ["text/plain"],
    default_output_modes = ["text/plain"],
)

RUNBOOKS = {
    "RB-2001": {
        "title":    "HikariCP Connection Pool Exhaustion",
        "keywords": ["hikaricp", "pool", "connection", "jdbc", "database"],
        "steps": [
            "1. pg_terminate_backend long-running queries: SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state='active' AND duration > interval '30 seconds'",
            "2. Temporarily reduce maximumPoolSize to 10 in HikariCP config",
            "3. kubectl rollout undo deployment/customer-api --to-revision=<prev>",
            "4. Watch metric: hikaricp_connections_pending should drop to 0",
            "5. After stability: add missing index concurrently, then re-deploy",
        ],
    },
    "RB-2002": {
        "title":    "Kafka Consumer Group Lag",
        "keywords": ["kafka", "consumer", "lag", "rebalance", "partition"],
        "steps": [
            "1. Check lag: kafka-consumer-groups.sh --describe --group <group>",
            "2. Increase session.timeout.ms to 45000, heartbeat.interval.ms to 15000",
            "3. Reduce max.poll.records to 100",
            "4. Restart consumer pods one at a time if rebalance storm",
            "5. Verify idempotency key present on all produced events",
        ],
    },
    "RB-2003": {
        "title":    "Redis Cache Stampede",
        "keywords": ["redis", "cache", "stampede", "ttl", "thundering"],
        "steps": [
            "1. Identify expiring keys: redis-cli --scan --pattern 'prefix:*'",
            "2. Add jitter ±10%% to all SET commands TTL values",
            "3. Enable probabilistic early expiration (PER) on hot keys",
            "4. Temporarily increase Redis max memory limit",
            "5. Monitor cache hit rate — target >90%% within 5 minutes",
        ],
    },
}


class RunbookExecutor(AgentExecutor):

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        query      = _extract_text(context.message)
        task_id    = context.task_id
        context_id = context.context_id
        print(f"  [runbook] RECV task_id={task_id[:8]} query='{query[:60]}'")

        await event_queue.enqueue_event(
            Task(id=task_id, context_id=context_id,
                 status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED))
        )
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=task_id, context_id=context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
            )
        )

        q = query.lower()
        best_score, best_rb = 0, None
        for rb_id, rb in RUNBOOKS.items():
            score = sum(1 for kw in rb["keywords"] if kw in q)
            if score > best_score:
                best_score, best_rb = score, (rb_id, rb)

        if best_rb:
            rb_id, rb = best_rb
            text = f"{rb_id}: {rb['title']}\n" + "\n".join(rb["steps"])
        else:
            text = "No matching runbook found. Escalate to on-call SRE."

        print(f"  [runbook] DONE  task_id={task_id[:8]} matched={best_rb[0] if best_rb else 'none'}")

        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=task_id, context_id=context_id,
                status=TaskStatus(
                    state   = TaskState.TASK_STATE_COMPLETED,
                    message = _text_message(text, role=Role.ROLE_AGENT),
                ),
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=context.task_id, context_id=context.context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_CANCELED),
            )
        )


if __name__ == "__main__":
    from .agent_factory import run_agent
    print(f"[runbook-agent] A2A server on port {PORTS['runbook']}")
    run_agent(CARD, RunbookExecutor(), PORTS["runbook"])
