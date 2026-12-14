"""
CONCEPT: Multi-Agent Communication — Protocols, Reliability, Resiliency
========================================================================
In a distributed multi-agent system agents don't share memory or a process.
They communicate by passing messages. The key questions are:

  1. What PROTOCOL do they use?         (A2A, MCP, OpenAI Swarm, custom HTTP)
  2. How is a message ROUTED?           (orchestrator, peer-to-peer, pub/sub)
  3. How do they stay RELIABLE?         (retries, idempotency, dead-letter queue)
  4. How do they stay RESILIENT?        (circuit breaker, timeout, fallback)
  5. How is STATE shared safely?        (shared store vs. message payload)

PROTOCOLS IN PRODUCTION
  MCP  (Model Context Protocol)  — JSON-RPC 2.0 over stdio/SSE/HTTP.
       Tools, resources, prompts. Claude Desktop, Cursor use this.

  A2A  (Agent-to-Agent, Google)  — HTTP REST + Server-Sent Events.
       Agents advertise an AgentCard (name, skills, endpoint).
       Tasks are async: POST /tasks -> task_id, GET /tasks/{id} to poll.

  OpenAI Swarm                   — Python library. Agents hand off via
       return values. Single process, not distributed.

  LangGraph                      — State machine + checkpointer.
       Agents are nodes. State passes through edges. Checkpointer gives
       durable state across restarts (PostgreSQL).

  Custom HTTP                    — Any FastAPI endpoint that accepts and
       returns a typed Pydantic payload. This is what most real systems use.

This file implements:
  - AgentCard / skill registration (A2A-inspired)
  - Typed message envelope with idempotency key
  - Orchestrator routing messages to specialist agents
  - Retry + timeout on every inter-agent call
  - Dead-letter queue for permanently failed messages
  - Shared blackboard state (the shared-memory pattern)
  - LangGraph supervisor graph (the standard LangChain multi-agent pattern)

Run:  uv run python learn/26_multi_agent_communication.py
Requires: GROQ_API_KEY in .env
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# =============================================================================
# PART 1 — MESSAGE ENVELOPE  (the universal currency of agent communication)
# =============================================================================
# Every message between agents carries:
#   - idempotency_key  : deterministic hash of content, used to deduplicate retries
#   - correlation_id   : links a request to its reply (trace a full conversation)
#   - sender / recipient : who sent / who should handle
#   - payload          : the actual content (typed Pydantic in production)
#   - attempt          : how many times this message has been tried

class MessageStatus(str, Enum):
    PENDING    = "pending"
    PROCESSING = "processing"
    DONE       = "done"
    FAILED     = "failed"
    DLQ        = "dlq"       # dead-letter queue — permanently failed


@dataclass
class AgentMessage:
    sender:          str
    recipient:       str
    task_type:       str
    payload:         dict[str, Any]
    correlation_id:  str = field(default_factory=lambda: str(uuid.uuid4()))
    idempotency_key: str = field(default="")
    attempt:         int = 0
    status:          MessageStatus = MessageStatus.PENDING
    result:          Any = None
    error:           str = ""

    def __post_init__(self):
        if not self.idempotency_key:
            # Deterministic hash: same sender + task_type + payload = same key
            content = json.dumps(
                {"sender": self.sender, "task_type": self.task_type, "payload": self.payload},
                sort_keys=True
            )
            self.idempotency_key = hashlib.sha256(content.encode()).hexdigest()[:16]


# =============================================================================
# PART 2 — AGENT CARD  (A2A-inspired self-description)
# Every agent publishes what it can do so the orchestrator can route correctly.
# =============================================================================

@dataclass(frozen=True)
class Skill:
    name:        str
    description: str
    input_type:  str   # e.g. "query:str"
    output_type: str   # e.g. "summary:str"


@dataclass
class AgentCard:
    agent_id:    str
    name:        str
    description: str
    skills:      list[Skill]
    endpoint:    str = ""   # "http://host:port/agent" in real deployment

    def can_handle(self, task_type: str) -> bool:
        return any(s.name == task_type for s in self.skills)


# =============================================================================
# PART 3 — SPECIALIST AGENTS
# =============================================================================

class BaseAgent:
    def __init__(self, card: AgentCard):
        self.card = card
        self._llm = get_chat_model()

    def handle(self, message: AgentMessage) -> Any:
        raise NotImplementedError

    def __repr__(self):
        return f"Agent({self.card.agent_id})"


class TriageAgent(BaseAgent):
    """Classifies the incident query: what kind of help is needed?"""

    PROMPT = ChatPromptTemplate.from_messages([
        ("system",
         "You are an incident triage agent. Classify this query into one of: "
         "root_cause | remediation | runbook | statistics | unknown. "
         "Respond with exactly one word."),
        ("human", "{query}"),
    ])

    def handle(self, message: AgentMessage) -> str:
        query = message.payload.get("query", "")
        chain = self.PROMPT | self._llm | StrOutputParser()
        label = chain.invoke({"query": query}).strip().lower().split()[0]
        valid = {"root_cause", "remediation", "runbook", "statistics", "unknown"}
        return label if label in valid else "unknown"


class RootCauseAgent(BaseAgent):
    """Deep analysis of incident root causes."""

    PROMPT = ChatPromptTemplate.from_messages([
        ("system",
         "You are an expert SRE root-cause analyst. "
         "Provide a structured root cause analysis based on the context. "
         "Be concise. Answer in 2-3 sentences."),
        ("human", "Context:\n{context}\n\nQuery: {query}"),
    ])

    KNOWLEDGE = """
INC-1001: v4.18.2 added unindexed JPA query on customer_sessions (18.4 M rows).
HikariCP pool exhausted. Retry amplification (Resilience4j 5x) made it 4.6x worse.
"""

    def handle(self, message: AgentMessage) -> str:
        chain = self.PROMPT | self._llm | StrOutputParser()
        return chain.invoke({"context": self.KNOWLEDGE, "query": message.payload["query"]})


class RemediationAgent(BaseAgent):
    """Suggests fixes and corrective actions."""

    PROMPT = ChatPromptTemplate.from_messages([
        ("system",
         "You are a remediation specialist. Suggest 2-3 concrete actions "
         "to fix or prevent the described incident. Be specific, one sentence each."),
        ("human", "Context:\n{context}\n\nQuery: {query}"),
    ])

    KNOWLEDGE = """
INC-1001 fixes: rollback v4.18.1, pg_terminate_backend, add composite index,
decouple readiness probes (ADR-3002), cap retries at 2 with jitter.
"""

    def handle(self, message: AgentMessage) -> str:
        chain = self.PROMPT | self._llm | StrOutputParser()
        return chain.invoke({"context": self.KNOWLEDGE, "query": message.payload["query"]})


class RunbookAgent(BaseAgent):
    """Returns the relevant runbook for a problem."""

    def handle(self, message: AgentMessage) -> str:
        query = message.payload.get("query", "").lower()
        if "hikaricp" in query or "pool" in query or "connection" in query:
            return (
                "RB-2001 HikariCP Recovery:\n"
                "1. pg_terminate_backend long-running queries\n"
                "2. Temporarily reduce maximumPoolSize\n"
                "3. kubectl rollout undo deployment/customer-api\n"
                "4. Monitor hikaricp_connections_pending metric"
            )
        return "No matching runbook found. Escalate to on-call SRE."


class StatisticsAgent(BaseAgent):
    """Returns incident statistics and summaries."""

    STATS = {
        "total": 3,
        "by_severity": {"SEV-1": 1, "SEV-2": 2},
        "by_service": {"customer-api": 1, "order-processor": 1, "auth-service": 1},
        "avg_duration_minutes": 71,
    }

    def handle(self, message: AgentMessage) -> str:
        return json.dumps(self.STATS, indent=2)


# =============================================================================
# PART 4 — ORCHESTRATOR WITH RELIABILITY LAYER
# Routes messages, retries on failure, sends to DLQ after max attempts.
# =============================================================================

@dataclass
class DeadLetterEntry:
    message:    AgentMessage
    final_error: str
    failed_at:  float = field(default_factory=time.time)


class AgentOrchestrator:
    """
    Central router that:
      1. Maintains a registry of agent cards
      2. Routes messages to the right agent by task_type
      3. Retries on failure (up to max_retries)
      4. Sends permanently failed messages to the DLQ
      5. Deduplicates retried messages via idempotency_key
      6. Enforces per-call timeout
    """

    def __init__(self, max_retries: int = 3, timeout_s: float = 30.0):
        self._agents:   dict[str, BaseAgent]       = {}
        self._cards:    dict[str, AgentCard]        = {}
        self._dlq:      list[DeadLetterEntry]       = []
        self._done:     dict[str, Any]              = {}  # idempotency cache
        self.max_retries = max_retries
        self.timeout_s   = timeout_s

    def register(self, agent: BaseAgent) -> None:
        self._agents[agent.card.agent_id] = agent
        self._cards[agent.card.agent_id]  = agent.card
        print(f"  [registry] registered: {agent.card.agent_id} "
              f"skills={[s.name for s in agent.card.skills]}")

    def discover(self, task_type: str) -> BaseAgent | None:
        """Find the first agent that can handle this task_type."""
        for agent in self._agents.values():
            if agent.card.can_handle(task_type):
                return agent
        return None

    def dispatch(self, message: AgentMessage) -> Any:
        """
        Dispatch a message with retry + timeout + idempotency + DLQ.
        """
        # --- Idempotency: return cached result for duplicate messages ---
        if message.idempotency_key in self._done:
            print(f"  [orchestrator] IDEMPOTENT HIT for {message.idempotency_key[:8]}")
            return self._done[message.idempotency_key]

        agent = self.discover(message.task_type)
        if agent is None:
            raise RuntimeError(f"No agent registered for task_type='{message.task_type}'")

        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            message.attempt = attempt
            message.status  = MessageStatus.PROCESSING
            print(f"  [orchestrator] attempt={attempt} "
                  f"task={message.task_type} -> {agent.card.agent_id}")
            try:
                # --- Timeout guard ---
                result = _run_with_timeout(lambda m=message: agent.handle(m), self.timeout_s)
                message.status = MessageStatus.DONE
                message.result = result
                self._done[message.idempotency_key] = result   # cache for idempotency
                return result
            except TimeoutError:
                last_error = f"Timeout after {self.timeout_s}s"
                print(f"  [orchestrator] TIMEOUT on attempt {attempt}")
            except Exception as exc:
                last_error = str(exc)
                print(f"  [orchestrator] ERROR on attempt {attempt}: {last_error[:60]}")
                if attempt < self.max_retries:
                    wait = 2 ** (attempt - 1)   # exponential backoff
                    print(f"  [orchestrator] backing off {wait}s...")
                    time.sleep(wait * 0.01)      # scaled down for demo

        # --- Dead-letter queue ---
        message.status = MessageStatus.DLQ
        message.error  = last_error
        self._dlq.append(DeadLetterEntry(message=message, final_error=last_error))
        print(f"  [orchestrator] SENT TO DLQ: {message.task_type} "
              f"after {self.max_retries} attempts")
        raise RuntimeError(f"Message sent to DLQ after {self.max_retries} attempts: {last_error}")

    @property
    def dlq(self) -> list[DeadLetterEntry]:
        return list(self._dlq)


def _run_with_timeout(fn, timeout_s: float = 30.0) -> Any:
    """Run fn() in a thread with a wall-clock timeout."""
    import threading
    result: list[Any]        = []
    error:  list[BaseException] = []

    def target():
        try:
            result.append(fn())
        except Exception as e:
            error.append(e)

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        raise TimeoutError(f"exceeded {timeout_s}s")
    if error:
        raise error[0]
    return result[0]


# =============================================================================
# PART 5 — BLACKBOARD  (shared state without tight coupling)
# =============================================================================
# In a distributed system agents can't share Python objects.
# A blackboard is a shared store (Redis / PostgreSQL in production)
# that any agent can read/write. Agents remain decoupled — they don't
# call each other; they post to and read from the blackboard.

class Blackboard:
    """In-memory stand-in for Redis / PostgreSQL shared state."""

    def __init__(self):
        self._store: dict[str, Any] = {}
        self._log:   list[str]      = []

    def write(self, key: str, value: Any, agent_id: str) -> None:
        self._store[key] = value
        self._log.append(f"{agent_id} wrote '{key}'")

    def read(self, key: str) -> Any:
        return self._store.get(key)

    def keys(self) -> list[str]:
        return list(self._store.keys())

    def audit_log(self) -> list[str]:
        return list(self._log)


# =============================================================================
# PART 6 — LANGGRAPH SUPERVISOR  (the standard LangChain pattern)
# =============================================================================
# A supervisor agent reads the latest message, decides which worker to call,
# calls it via tool, and loops until the task is complete.

class SupervisorState(TypedDict):
    messages:   Annotated[list[BaseMessage], add_messages]
    next_agent: str


WORKER_SYSTEM = {
    "root_cause_worker":  "You are an SRE root cause analyst. Answer in 2 sentences. Context: INC-1001 caused by unindexed JPA query on customer_sessions.",
    "remediation_worker": "You are a remediation specialist. Suggest 2 concrete fixes. Context: INC-1001 fix: rollback + composite index + decouple readiness probes.",
    "runbook_worker":     "You are a runbook specialist. Return RB-2001 steps: pg_terminate_backend, reduce pool, rollback, monitor.",
}

@tool
def call_root_cause_worker(query: str) -> str:
    """Call the root cause analysis specialist for deep incident analysis."""
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_messages([
        ("system", WORKER_SYSTEM["root_cause_worker"]),
        ("human", "{query}"),
    ])
    return (prompt | llm | StrOutputParser()).invoke({"query": query})

@tool
def call_remediation_worker(query: str) -> str:
    """Call the remediation specialist for fix suggestions."""
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_messages([
        ("system", WORKER_SYSTEM["remediation_worker"]),
        ("human", "{query}"),
    ])
    return (prompt | llm | StrOutputParser()).invoke({"query": query})

@tool
def call_runbook_worker(query: str) -> str:
    """Call the runbook specialist to retrieve a relevant runbook."""
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_messages([
        ("system", WORKER_SYSTEM["runbook_worker"]),
        ("human", "{query}"),
    ])
    return (prompt | llm | StrOutputParser()).invoke({"query": query})


SUPERVISOR_TOOLS = [call_root_cause_worker, call_remediation_worker, call_runbook_worker]
TOOL_NAMES = ", ".join(t.name for t in SUPERVISOR_TOOLS)

SUPERVISOR_SYSTEM = f"""\
You are an incident intelligence supervisor. Route user queries to the right worker.
Available workers (call by exact name): {TOOL_NAMES}
- root_cause: deep analysis, why something happened
- remediation: how to fix it
- runbook: step-by-step procedure
Answer in one final message after receiving the worker result.
"""


def build_supervisor_graph():
    llm = get_chat_model().bind_tools(SUPERVISOR_TOOLS)

    def supervisor_node(state: SupervisorState) -> SupervisorState:
        messages = [SystemMessage(content=SUPERVISOR_SYSTEM)] + state["messages"]
        try:
            response = llm.invoke(messages)
        except Exception as exc:
            # Tool hallucination guard — same pattern as learn/08_agent_tools.py
            response = AIMessage(content=f"Could not route: {str(exc)[:80]}")
        return {"messages": [response]}

    def route(state: SupervisorState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(SupervisorState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("tools", ToolNode(SUPERVISOR_TOOLS))
    graph.set_entry_point("supervisor")
    graph.add_conditional_edges("supervisor", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "supervisor")
    return graph.compile()


# =============================================================================
# DEMO
# =============================================================================

def _hr(title: str) -> None:
    print(f"\n{'='*62}\n  {title}\n{'='*62}")


if __name__ == "__main__":
    print_primm_header(
        title="26 — Multi-Agent Communication, Idempotency, DLQ & Blackboard",
        subgoals=[
            "Register A2A-inspired AgentCards and dispatch correlated messages",
            "Prevent duplicate execution using deterministic idempotency keys & DLQ",
            "Coordinate workers via shared Blackboard and LangGraph Supervisor",
        ],
        predict_questions=[
            "Why does dispatching the same AgentMessage twice return the cached result cleanly?",
            "When an unroutable task_type arrives, why does the orchestrator move it to DLQ?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic multi-agent orchestration]\n")

    # --- Part 1: register agents ---
    _hr("1. AGENT REGISTRY (A2A-inspired AgentCards)")
    orchestrator = AgentOrchestrator(max_retries=2, timeout_s=20.0)

    orchestrator.register(TriageAgent(AgentCard(
        agent_id="triage-001", name="Triage", description="Classify incident queries",
        skills=[Skill("triage", "Classify query intent", "query:str", "category:str")],
    )))
    orchestrator.register(RootCauseAgent(AgentCard(
        agent_id="rootcause-001", name="Root Cause Analyst", description="Deep RCA",
        skills=[Skill("root_cause", "Analyse root cause", "query:str", "analysis:str")],
    )))
    orchestrator.register(RemediationAgent(AgentCard(
        agent_id="remediation-001", name="Remediation Specialist", description="Suggest fixes",
        skills=[Skill("remediation", "Suggest fixes", "query:str", "fixes:str")],
    )))
    orchestrator.register(RunbookAgent(AgentCard(
        agent_id="runbook-001", name="Runbook Specialist", description="Return runbooks",
        skills=[Skill("runbook", "Return runbook", "query:str", "steps:str")],
    )))
    orchestrator.register(StatisticsAgent(AgentCard(
        agent_id="stats-001", name="Statistics Agent", description="Incident stats",
        skills=[Skill("statistics", "Return stats", "query:str", "stats:str")],
    )))

    # --- Part 2: orchestrator routing ---
    _hr("2. ORCHESTRATOR ROUTING")
    queries = [
        ("What was the root cause of INC-1001?",     "root_cause"),
        ("How do I recover from pool exhaustion?",   "runbook"),
        ("How many incidents do we have?",           "statistics"),
    ]
    for query, task_type in queries:
        print(f"\n  Q: '{query}'")
        msg = AgentMessage(
            sender="user", recipient="orchestrator",
            task_type=task_type, payload={"query": query},
        )
        try:
            result = orchestrator.dispatch(msg)
            safe = str(result).encode("ascii", "replace").decode("ascii")
            print(f"  Result: {safe[:120]}")
        except RuntimeError as e:
            print(f"  FAILED: {e}")

    # --- Part 3: idempotency ---
    _hr("3. IDEMPOTENCY — same message dispatched twice")
    msg = AgentMessage(
        sender="user", recipient="orchestrator",
        task_type="statistics", payload={"query": "stats"},
    )
    r1 = orchestrator.dispatch(msg)
    r2 = orchestrator.dispatch(msg)   # second call returns cached result
    print(f"  Both results identical: {r1 == r2}")

    # --- Part 4: DLQ demo ---
    _hr("4. DEAD-LETTER QUEUE — unroutable message")
    try:
        bad_msg = AgentMessage(
            sender="user", recipient="orchestrator",
            task_type="nonexistent_task", payload={"query": "?"},
        )
        orchestrator.dispatch(bad_msg)
    except RuntimeError as e:
        print(f"  Caught: {e}")
    print(f"  DLQ size: {len(orchestrator.dlq)}")

    # --- Part 5: Blackboard ---
    _hr("5. BLACKBOARD SHARED STATE")
    board = Blackboard()
    board.write("triage_result",    "root_cause",                 "triage-001")
    board.write("root_cause_found", "unindexed JPA query",        "rootcause-001")
    board.write("remediation_sent", ["rollback", "add index"],    "remediation-001")

    print(f"  Keys on board: {board.keys()}")
    print(f"  triage says  : {board.read('triage_result')}")
    print(f"  Audit log    :")
    for entry in board.audit_log():
        print(f"    {entry}")

    # --- Part 6: LangGraph Supervisor ---
    _hr("6. LANGGRAPH SUPERVISOR GRAPH")
    supervisor = build_supervisor_graph()
    test_q = "What was the root cause of the HikariCP connection pool exhaustion?"
    print(f"\n  Q: {test_q}")
    state = supervisor.invoke({"messages": [HumanMessage(content=test_q)], "next_agent": ""})
    final_msgs = [m for m in state["messages"] if isinstance(m, AIMessage) and not m.tool_calls]
    if final_msgs:
        safe = final_msgs[-1].content.encode("ascii", "replace").decode("ascii")
        print(f"  Supervisor answer: {safe[:200]}")

    # --- Summary ---
    _hr("PROTOCOLS SUMMARY")
    print("""
  MCP  (stdio / SSE / HTTP)
    JSON-RPC 2.0. Tools, Resources, Prompts. Single server-to-client.
    Best for: exposing a knowledge base as LLM-callable tools.
    Not for:  peer-to-peer agent coordination.

  A2A  (HTTP REST + SSE, Google spec)
    Agents publish an AgentCard (skills, endpoint).
    Orchestrator discovers agents, sends Tasks, polls for results.
    Idempotency via task_id. Async by design (long-running tasks).
    Best for: distributed microservices-style agents.

  LangGraph Supervisor
    Supervisor node decides which worker node to invoke.
    State flows through edges. Checkpointer gives durable state.
    Best for: multi-step tasks within one deployment.

  RELIABILITY PATTERNS
    Idempotency key   : deterministic hash of message content.
                        Retried messages return cached result, not duplicate work.
    Retry + backoff   : attempt=1 -> 1s, attempt=2 -> 2s, attempt=3 -> 4s.
    Timeout guard     : wall-clock cap on each agent call. No unbounded waits.
    Dead-letter queue : after max_retries, message is preserved for inspection.
                        Human or recovery job can replay from DLQ.
    Circuit breaker   : stop sending to a down agent (see learn/20_resiliency.py).
    Blackboard        : agents post results to shared store (Redis / Postgres).
                        Decouples agents — no direct peer-to-peer calls needed.
""")
