"""
CONCEPT: Agentic Chatbot with Multi-Turn Memory
================================================
Demonstrates three types of memory in one chatbot:
  1. Short-term  — conversation history in the request (in-context window)
  2. Semantic    — vector search over incident knowledge (external memory)
  3. Episodic    — structured incident records retrieved by ID

The chatbot maintains conversation state between turns using LangGraph's
checkpointer (in-memory for this demo; replace with PostgresSaver for prod).

Run: uv run python learn/10_agentic_chatbot.py
Requires: GROQ_API_KEY in .env
"""

from __future__ import annotations

import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# KNOWLEDGE BASE (simulates the PGVectorStore + PostgreSQL backend)
# ---------------------------------------------------------------------------

INCIDENTS = {
    "INC-1001": {
        "title": "Customer API latency spike — HikariCP exhaustion",
        "severity": "SEV-1",
        "service": "customer-api",
        "root_cause": "Unindexed JPA query on customer_sessions (18.4 M rows) in v4.18.2.",
        "fix": "Rollback to v4.18.1, add composite index idx_customer_sessions_tenant_state.",
        "lesson": "Unbounded retries convert a slow DB query into systemic amplification.",
        "tags": ["database", "hikaricp", "connection-pool", "rollback"],
    },
    "INC-1002": {
        "title": "Order processor Kafka consumer lag and duplicate fulfillment",
        "severity": "SEV-2",
        "service": "order-processor",
        "root_cause": "Kafka consumer group rebalance storm after broker partition increase.",
        "fix": "Increase session.timeout.ms, add idempotency key on fulfillment events.",
        "lesson": "Partition changes must be coordinated with consumer group session timeouts.",
        "tags": ["kafka", "rebalance", "duplicate-events"],
    },
    "INC-1003": {
        "title": "Auth service Redis cache stampede",
        "severity": "SEV-2",
        "service": "auth-service",
        "root_cause": "Bulk TTL expiry at the same second triggered thundering-herd spike.",
        "fix": "Add jitter to TTL values, implement probabilistic early expiration.",
        "lesson": "Synchronised TTLs cause stampedes under high read load.",
        "tags": ["redis", "cache", "stampede", "ttl"],
    },
}


# ---------------------------------------------------------------------------
# TOOLS — the chatbot can call these at any turn
# ---------------------------------------------------------------------------

@tool
def search_incidents(query: str) -> str:
    """
    Search incident postmortems semantically.
    Use this when the user asks about past incidents, root causes, or fixes.
    """
    q = query.lower()
    results = []
    for inc_id, inc in INCIDENTS.items():
        score = sum(
            1 for tag in inc["tags"] if tag in q
        ) + (1 if any(w in inc["root_cause"].lower() for w in q.split()) else 0)
        if score > 0:
            results.append((score, inc_id, inc))

    if not results:
        # Fall back: return all summaries
        return json.dumps([
            {"id": k, "title": v["title"], "severity": v["severity"]}
            for k, v in INCIDENTS.items()
        ])

    results.sort(key=lambda x: x[0], reverse=True)
    return json.dumps([
        {"id": inc_id, "title": inc["title"], "root_cause": inc["root_cause"], "fix": inc["fix"]}
        for _, inc_id, inc in results[:3]
    ], indent=2)


@tool
def get_incident_detail(incident_id: str) -> str:
    """
    Retrieve full details of a specific incident by its ID (e.g. INC-1001).
    Use this when the user asks for details about a specific incident.
    """
    inc = INCIDENTS.get(incident_id.upper())
    if not inc:
        return f"Incident {incident_id} not found."
    return json.dumps({**inc, "id": incident_id.upper()}, indent=2)


@tool
def summarise_lessons_learned() -> str:
    """
    Return the key lessons learned across all incidents.
    Use this when the user asks for patterns, common themes, or retrospective insights.
    """
    lessons = [
        {"incident": inc_id, "lesson": inc["lesson"]}
        for inc_id, inc in INCIDENTS.items()
    ]
    return json.dumps(lessons, indent=2)


# ---------------------------------------------------------------------------
# CHATBOT GRAPH
# ---------------------------------------------------------------------------

TOOLS = [search_incidents, get_incident_detail, summarise_lessons_learned]

SYSTEM_MESSAGE = SystemMessage(content="""\
You are an SRE incident intelligence assistant. You help engineers understand
past incidents, root causes, corrective actions, and lessons learned.

You have access to the incident knowledge base through your tools.
Always cite the incident ID when referencing a specific incident.
If you cannot find the information, say so rather than guessing.
""")


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def call_model(state: ChatState) -> ChatState:
    llm = get_chat_model()
    llm_with_tools = llm.bind_tools(TOOLS)
    # Prepend system message if not already present
    messages = state["messages"]
    if not isinstance(messages[0], SystemMessage):
        messages = [SYSTEM_MESSAGE] + messages
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def should_continue(state: ChatState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


def build_chatbot():
    graph = StateGraph(ChatState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    # MemorySaver persists state between turns using thread_id
    # In production, replace with: from langgraph.checkpoint.postgres import PostgresSaver
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# MULTI-TURN DEMO
# ---------------------------------------------------------------------------

def chat_session() -> None:
    """Simulate a multi-turn conversation with persistent memory."""
    chatbot = build_chatbot()
    thread = {"configurable": {"thread_id": "demo-session-1"}}

    conversation = [
        "What incidents involved database problems?",
        "Tell me more about INC-1001 specifically.",
        "What lesson should we apply to prevent similar issues?",   # references prior context
        "What are the common lessons across ALL incidents?",
    ]

    for user_msg in conversation:
        print(f"\n{'─'*60}")
        print(f"User: {user_msg}")

        result = chatbot.invoke(
            {"messages": [HumanMessage(content=user_msg)]},
            config=thread,          # same thread_id = same conversation history
        )

        # Last message is the AI's final response
        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage) and not m.tool_calls]
        if ai_messages:
            print(f"Bot: {ai_messages[-1].content}")


if __name__ == "__main__":
    print_primm_header(
        title="10 — Agentic Chatbot with Multi-Turn Memory",
        subgoals=[
            "Combine short-term thread state (MemorySaver) with external search tools",
            "Bind semantic + episodic tools to the LangGraph agent loop",
            "Reuse the same thread_id across turns so context carries forward",
        ],
        predict_questions=[
            "What happens if you pass a new thread_id on turn 2?",
            "Why does MemorySaver fail in multi-worker production without PostgresSaver?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: MemorySaver + deterministic tools]\n")
    chat_session()
