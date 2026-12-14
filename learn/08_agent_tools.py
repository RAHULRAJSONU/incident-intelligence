"""
CONCEPT: AI Agents & Tool Use (Function Calling)
=================================================
Builds a LangGraph ReACT agent with three domain tools:
  1. search_incidents   — semantic search over incident postmortems
  2. get_severity_stats — count incidents by severity
  3. draft_jira_ticket  — generate a Jira ticket draft (mock)

The LLM decides which tool(s) to call, in what order, based on the question.

Run: uv run python learn/08_agent_tools.py
Requires: GROQ_API_KEY in .env  (no DB needed — uses in-memory store)
"""

from __future__ import annotations

import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# IN-MEMORY INCIDENT KNOWLEDGE BASE (no DB required for this demo)
# ---------------------------------------------------------------------------

INCIDENTS = [
    {
        "id": "INC-1001",
        "summary": "HikariCP connection pool exhaustion from unindexed JPA query on customer_sessions (18.4 M rows). v4.18.2 rollback resolved it.",
        "severity": "SEV-1",
        "service": "customer-api",
        "tags": ["database", "connection-pool", "hikaricp", "rollback"],
    },
    {
        "id": "INC-1002",
        "summary": "Kafka consumer group rebalance storm caused message lag and duplicate fulfillment events in order-processor.",
        "severity": "SEV-2",
        "service": "order-processor",
        "tags": ["kafka", "rebalance", "duplicate-events", "consumer-lag"],
    },
    {
        "id": "INC-1003",
        "summary": "Redis cache stampede after bulk TTL expiry reset under high read load. Thundering-herd spike hit auth-service.",
        "severity": "SEV-2",
        "service": "auth-service",
        "tags": ["redis", "cache", "stampede", "thundering-herd"],
    },
]


# ---------------------------------------------------------------------------
# TOOL DEFINITIONS — @tool decorator converts a plain function into an
# LLM-callable tool. The docstring is the tool description the LLM sees.
# ---------------------------------------------------------------------------

@tool
def search_incidents(query: str) -> str:
    """
    Search the incident knowledge base. Call this tool to find information
    about past incidents, root causes, corrective actions, or affected services.
    The query parameter should be a keyword or phrase describing what to find.
    """
    query_lower = query.lower()
    # Simple keyword match (in production: semantic vector search)
    results = [
        inc for inc in INCIDENTS
        if any(
            keyword in inc["summary"].lower() or keyword in " ".join(inc["tags"])
            for keyword in query_lower.split()
        )
    ]
    if not results:
        return json.dumps(INCIDENTS)
    return json.dumps(results, indent=2)


@tool
def get_severity_stats() -> str:
    """
    Count and return how many incidents exist for each severity level (SEV-1, SEV-2, etc).
    Call this tool when asked about incident counts, distributions, or statistics.
    Takes no arguments.
    """
    from collections import Counter
    counts = Counter(inc["severity"] for inc in INCIDENTS)
    stats = dict(counts.most_common())
    return json.dumps({"severity_distribution": stats, "total": len(INCIDENTS)})


@tool
def draft_jira_ticket(title: str, description: str, priority: str = "High") -> str:
    """
    Create a draft Jira ticket for an incident or action item.
    Call this when asked to create, draft, or file a ticket.
    Parameters: title (string), description (string), priority (string, default High).
    Returns a mock ticket URL.
    """
    ticket = {
        "ticket_id": "INC-9999",
        "title": title,
        "description": description,
        "priority": priority,
        "status": "DRAFT",
        "url": f"https://jira.example.invalid/browse/INC-9999",
    }
    return json.dumps(ticket, indent=2)


# ---------------------------------------------------------------------------
# AGENT GRAPH — ReACT loop via LangGraph
# ---------------------------------------------------------------------------

TOOLS = [search_incidents, get_severity_stats, draft_jira_ticket]

# State: a list of messages that grows with each turn
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_agent():
    llm = get_chat_model()
    # Include a system message that names available tools explicitly —
    # prevents Qwen from hallucinating tool names.
    tool_names = ", ".join(t.name for t in TOOLS)
    system_msg = (
        f"You are an SRE incident assistant. You have exactly these tools available: "
        f"{tool_names}. Only call tools by their exact names."
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    def call_model(state: AgentState) -> AgentState:
        """Agent node: LLM decides whether to call a tool or give a final answer."""
        from langchain_core.messages import SystemMessage as _Sys, ToolMessage as _TM
        try:
            import groq as _groq
            bad_req_err = _groq.BadRequestError
        except ImportError:
            bad_req_err = RuntimeError
        messages = state["messages"]
        if not any(isinstance(m, _Sys) for m in messages):
            messages = [_Sys(content=system_msg)] + list(messages)
        try:
            response = llm_with_tools.invoke(messages)
        except bad_req_err as exc:
            # Qwen sometimes hallucinates a tool name the API rejects at the HTTP level.
            # Inject a correction message so the agent can try again.
            error_text = str(exc)
            correction = AIMessage(
                content="",
                tool_calls=[],
            )
            # Fake a ToolMessage so the loop can continue
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"I tried to call a non-existent tool. "
                            f"Available tools: {system_msg}. "
                            "Let me try again with the correct tool name."
                        )
                    )
                ]
            }
        # Guard: if LLM hallucinated a non-existent tool name, inject correction.
        if isinstance(response, AIMessage) and response.tool_calls:
            valid = {t.name for t in TOOLS}
            bad = [tc for tc in response.tool_calls if tc["name"] not in valid]
            if bad:
                corrections = [
                    _TM(
                        tool_call_id=tc["id"],
                        content=(
                            f"Error: '{tc['name']}' is not a valid tool. "
                            f"Available: {sorted(valid)}. Try again with the correct name."
                        ),
                    )
                    for tc in bad
                ]
                return {"messages": [response] + corrections}
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        """Route: if the last message has tool_calls → go to tools, else → END."""
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(TOOLS))

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")  # after tools, go back to agent

    return graph.compile()


# ---------------------------------------------------------------------------
# DEMO RUNS
# ---------------------------------------------------------------------------

def run_query(agent, question: str) -> None:
    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print('='*60)

    final_state = agent.invoke(
        {"messages": [HumanMessage(content=question)]}
    )

    # Print the ReACT trace
    for msg in final_state["messages"]:
        if isinstance(msg, HumanMessage):
            continue  # already printed
        elif isinstance(msg, AIMessage):
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"[TOOL CALL] {tc['name']}({tc['args']})")
            else:
                print(f"[ANSWER] {msg.content}")
        elif isinstance(msg, ToolMessage):
            print(f"[OBSERVATION] {msg.content[:200]}...")


if __name__ == "__main__":
    print_primm_header(
        title="08 — ReACT Agent & Tool Calling",
        subgoals=[
            "Expose domain helpers as schemas with @tool + docstrings",
            "Bind tools to the chat model and guard against hallucinated tool names",
            "Loop agent -> ToolNode -> agent until no tool_calls remain",
        ],
        predict_questions=[
            "Which node inspects AIMessage.tool_calls to stop the loop vs invoke tools?",
            "In query 4 (Redis + Jira), why can multiple tool calls run before the final answer?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic tool-call loop]\n")
    agent = build_agent()

    run_query(agent, "What was the root cause of the HikariCP incident?")
    run_query(agent, "How many SEV-1 incidents do we have?")
    run_query(agent, "Create a Jira ticket to add a composite index on customer_sessions to prevent future pool exhaustion.")
    run_query(agent, "Find any Redis-related incidents and then create a Jira ticket to review cache TTL settings.")
