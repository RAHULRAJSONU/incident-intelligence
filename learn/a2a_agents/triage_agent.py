"""
Triage Agent — port 9101   (real A2A server)

Implements AgentExecutor.execute() which is the A2A server contract.
Receives a Message, reads the text Part, calls the LLM, enqueues:
  1. TaskStatusUpdateEvent  WORKING   (agent is thinking)
  2. TaskStatusUpdateEvent  COMPLETED (with the result as a message)
"""
from __future__ import annotations

import uuid

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.types import (
    AgentCapabilities, AgentCard, AgentInterface, AgentSkill,
    Message, Part, Role, Task, TaskState, TaskStatus, TaskStatusUpdateEvent,
)

from incident_intelligence.generation.chain import create_chat_model
from .shared import PORTS, base_url

# ---------------------------------------------------------------------------
# A2A AgentCard — published at /.well-known/agent-card.json
# This is the standard discovery document every A2A client reads.
# ---------------------------------------------------------------------------
CARD = AgentCard(
    name        = "Triage Agent",
    description = "Classifies SRE incident queries by intent",
    version     = "1.0.0",
    skills      = [
        AgentSkill(
            id          = "triage",
            name        = "Classify incident query",
            description = "Classifies a query as: root_cause | remediation | runbook | statistics",
            tags        = ["triage", "classification", "sre"],
            examples    = ["What caused INC-1001?", "How do I fix pool exhaustion?"],
        )
    ],
    supported_interfaces = [
        AgentInterface(url=f"{base_url('triage')}/", protocol_binding="HTTP+JSON", protocol_version="1.0"),
    ],
    capabilities = AgentCapabilities(streaming=False),
    default_input_modes  = ["text/plain"],
    default_output_modes = ["text/plain"],
)

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Classify this SRE query. Respond with EXACTLY one word:\n"
     "root_cause | remediation | runbook | statistics\n"
     "root_cause  = why something failed\n"
     "remediation = how to fix it\n"
     "runbook     = step-by-step procedure\n"
     "statistics  = counts, metrics, summaries"
    ),
    ("human", "{query}"),
])


# ---------------------------------------------------------------------------
# AgentExecutor — the A2A execution contract
# ---------------------------------------------------------------------------
class TriageExecutor(AgentExecutor):

    def __init__(self):
        self._llm   = create_chat_model()
        self._chain = PROMPT | self._llm | StrOutputParser()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        # 1. Extract text from the incoming A2A Message
        query = _extract_text(context.message)
        task_id    = context.task_id
        context_id = context.context_id
        print(f"  [triage] RECV task_id={task_id[:8]} query='{query[:60]}'")

        # 1. Enqueue Task (required by A2A spec before any TaskStatusUpdateEvent)
        await event_queue.enqueue_event(
            Task(
                id         = task_id,
                context_id = context_id,
                status     = TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
            )
        )

        # 2. Signal WORKING
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id    = task_id,
                context_id = context_id,
                status     = TaskStatus(state=TaskState.TASK_STATE_WORKING),
            )
        )

        # 3. Run LLM
        raw   = self._chain.invoke({"query": query}).strip().lower().split()[0]
        valid = {"root_cause", "remediation", "runbook", "statistics"}
        label = raw if raw in valid else "root_cause"
        print(f"  [triage] DONE  task_id={task_id[:8]} label={label}")

        # 4. Signal COMPLETED with result as an A2A Message
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id    = task_id,
                context_id = context_id,
                status     = TaskStatus(
                    state   = TaskState.TASK_STATE_COMPLETED,
                    message = _text_message(label, role=Role.ROLE_AGENT),
                ),
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id    = context.task_id,
                context_id = context.context_id,
                status     = TaskStatus(state=TaskState.TASK_STATE_CANCELED),
            )
        )


# ---------------------------------------------------------------------------
# Helpers shared by all agent files
# ---------------------------------------------------------------------------
def _extract_text(message: Message | None) -> str:
    """Pull the first text Part out of an A2A Message."""
    if message is None:
        return ""
    for part in message.parts:
        if part.HasField("text"):
            return part.text
    return ""


def _text_message(text: str, role: Role = Role.ROLE_AGENT) -> Message:
    """Construct an A2A Message with a single text Part."""
    return Message(
        message_id = str(uuid.uuid4()),
        role       = role,
        parts      = [Part(text=text)],
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from .agent_factory import run_agent
    print(f"[triage-agent] A2A server on port {PORTS['triage']}")
    run_agent(CARD, TriageExecutor(), PORTS["triage"])
