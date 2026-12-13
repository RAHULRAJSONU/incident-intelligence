"""
Root-Cause Agent — port 9102   (real A2A server)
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
    name        = "Root Cause Analyst",
    description = "Deep analysis of incident root causes from postmortem data",
    version     = "1.0.0",
    skills      = [
        AgentSkill(
            id          = "root_cause",
            name        = "Analyse root cause",
            description = "Structured RCA: direct cause, contributing factors, timeline",
            tags        = ["root-cause", "analysis", "postmortem", "sre"],
            examples    = ["Why did INC-1001 fail?", "What caused the HikariCP exhaustion?"],
        )
    ],
    supported_interfaces = [
        AgentInterface(url=f"{base_url('root-cause')}/", protocol_binding="HTTP+JSON", protocol_version="1.0"),
    ],
    capabilities = AgentCapabilities(streaming=False),
    default_input_modes  = ["text/plain"],
    default_output_modes = ["text/plain"],
)

KNOWLEDGE = """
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

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a senior SRE root-cause analyst.\n"
     "Provide a structured root cause analysis based ONLY on the context.\n"
     "Format: 1) Direct cause  2) Contributing factors  3) Timeline summary.\n"
     "Be precise and cite incident IDs. Max 4 sentences total."
    ),
    ("human", "Knowledge base:\n{knowledge}\n\nQuery: {query}"),
])


class RootCauseExecutor(AgentExecutor):

    def __init__(self):
        self._llm   = create_chat_model()
        self._chain = PROMPT | self._llm | StrOutputParser()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        query      = _extract_text(context.message)
        task_id    = context.task_id
        context_id = context.context_id
        print(f"  [root-cause] RECV task_id={task_id[:8]} query='{query[:60]}'")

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
        print(f"  [root-cause] DONE  task_id={task_id[:8]}")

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
    print(f"[root-cause-agent] A2A server on port {PORTS['root-cause']}")
    run_agent(CARD, RootCauseExecutor(), PORTS["root-cause"])
