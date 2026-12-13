"""
Remediation Agent — port 9103   (real A2A server)
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.types import (
    AgentCapabilities, AgentCard, AgentInterface, AgentSkill,
    Task, TaskState, TaskStatus, TaskStatusUpdateEvent,
)

from incident_intelligence.generation.chain import create_chat_model
from .shared import PORTS, base_url
from .triage_agent import _extract_text, _text_message, Role

CARD = AgentCard(
    name        = "Remediation Specialist",
    description = "Suggests concrete fixes and corrective actions for incidents",
    version     = "1.0.0",
    skills      = [
        AgentSkill(
            id          = "remediation",
            name        = "Suggest remediation steps",
            description = "Returns 2-3 numbered concrete actions proven to fix the incident type",
            tags        = ["remediation", "fix", "corrective-action", "sre"],
            examples    = ["How do we fix pool exhaustion?", "What actions resolved INC-1001?"],
        )
    ],
    supported_interfaces = [
        AgentInterface(url=f"{base_url('remediation')}/", protocol_binding="HTTP+JSON", protocol_version="1.0"),
    ],
    capabilities = AgentCapabilities(streaming=False),
    default_input_modes  = ["text/plain"],
    default_output_modes = ["text/plain"],
)

KNOWLEDGE = """
INC-1001 fixes: rollback to v4.18.1, pg_terminate_backend on long queries,
add composite index idx_customer_sessions_tenant_state concurrently,
decouple readiness probes from PostgreSQL health (ADR-3002),
cap retries at 2 with exponential backoff + jitter (Resilience4j).

INC-1002 fixes: increase session.timeout.ms to 45000, reduce
max.poll.records to 100, add idempotency key on fulfillment events,
coordinate partition changes with consumer group session timeouts.

INC-1003 fixes: add ±10% jitter to all Redis TTL values,
implement probabilistic early expiration (PER algorithm).
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a remediation specialist. Based ONLY on the knowledge base, "
     "list 2-3 concrete actions proven to fix this type of incident. "
     "Number each action. One sentence each. Cite the incident ID."
    ),
    ("human", "Knowledge base:\n{knowledge}\n\nQuery: {query}"),
])


class RemediationExecutor(AgentExecutor):

    def __init__(self):
        self._llm   = create_chat_model()
        self._chain = PROMPT | self._llm | StrOutputParser()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        query      = _extract_text(context.message)
        task_id    = context.task_id
        context_id = context.context_id
        print(f"  [remediation] RECV task_id={task_id[:8]} query='{query[:60]}'")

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

        result = self._chain.invoke({"knowledge": KNOWLEDGE, "query": query})
        result = result.encode("utf-8", "replace").decode("utf-8")
        print(f"  [remediation] DONE  task_id={task_id[:8]}")

        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=task_id, context_id=context_id,
                status=TaskStatus(
                    state   = TaskState.TASK_STATE_COMPLETED,
                    message = _text_message(result, role=Role.ROLE_AGENT),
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
    print(f"[remediation-agent] A2A server on port {PORTS['remediation']}")
    run_agent(CARD, RemediationExecutor(), PORTS["remediation"])
