"""
CONCEPT: ReACT vs ReWOO Patterns
=================================
ReACT  — Reason + Act: interleave Thought → Action → Observation in a loop.
         Tools execute sequentially; each observation informs the next action.

ReWOO  — Reasoning Without Observation: plan ALL tool calls upfront,
         execute them in parallel, then synthesise. Faster for independent tasks.

Run: uv run python learn/14_react_rewoo.py
Requires: GROQ_API_KEY in .env
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# SHARED TOOLS (intentionally slow to illustrate parallelism benefit of ReWOO)
# ---------------------------------------------------------------------------

@tool
def search_incidents_by_service(service: str) -> str:
    """Search incidents for a specific service name."""
    time.sleep(0.1)  # simulate I/O
    DB = {
        "customer-api": [{"id": "INC-1001", "severity": "SEV-1", "cause": "unindexed query"}],
        "order-processor": [{"id": "INC-1002", "severity": "SEV-2", "cause": "kafka rebalance"}],
        "auth-service": [{"id": "INC-1003", "severity": "SEV-2", "cause": "redis stampede"}],
    }
    return json.dumps(DB.get(service.lower(), []))


@tool
def get_sla_budget(severity: str) -> str:
    """Return the SLA budget (error budget minutes per month) for a severity level."""
    time.sleep(0.1)
    SLA = {"SEV-1": 5, "SEV-2": 30, "SEV-3": 120}
    minutes = SLA.get(severity.upper(), 0)
    return json.dumps({"severity": severity, "monthly_budget_minutes": minutes})


@tool
def get_on_call_team(service: str) -> str:
    """Return the on-call team responsible for a service."""
    time.sleep(0.1)
    TEAMS = {
        "customer-api": "platform-sre",
        "order-processor": "fulfillment-eng",
        "auth-service": "identity-platform",
    }
    return json.dumps({"service": service, "team": TEAMS.get(service.lower(), "unknown")})


TOOLS = [search_incidents_by_service, get_sla_budget, get_on_call_team]

# ---------------------------------------------------------------------------
# REACT AGENT (sequential)
# ---------------------------------------------------------------------------

class ReactState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_react_agent():
    llm = get_chat_model().bind_tools(TOOLS)

    def agent_node(state: ReactState) -> ReactState:
        return {"messages": [llm.invoke(state["messages"])]}

    def route(state: ReactState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    g = StateGraph(ReactState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(TOOLS))
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


# ---------------------------------------------------------------------------
# REWOO AGENT (plan → parallel execute → synthesise)
# ---------------------------------------------------------------------------

PLAN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a planning agent. Given a question, output a JSON plan listing \
all tool calls needed. Each entry must have: tool_name, arguments (dict), result_var.

Available tools: search_incidents_by_service, get_sla_budget, get_on_call_team.

Respond ONLY with valid JSON. Example:
[
  {{"tool_name": "search_incidents_by_service", "arguments": {{"service": "customer-api"}}, "result_var": "E1"}},
  {{"tool_name": "get_sla_budget", "arguments": {{"severity": "SEV-1"}}, "result_var": "E2"}}
]""",
        ),
        ("human", "{question}"),
    ]
)

SOLVE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Synthesise the tool results to answer the original question. "
            "Be concise and cite the evidence.",
        ),
        ("human", "Question: {question}\n\nEvidence:\n{evidence}"),
    ]
)


def run_rewoo(question: str) -> str:
    llm = get_chat_model()

    # Step 1: Plan
    plan_response = (PLAN_PROMPT | llm | StrOutputParser()).invoke({"question": question})
    try:
        plan: list[dict[str, Any]] = json.loads(plan_response.strip())
    except json.JSONDecodeError:
        return f"Planning failed: {plan_response}"

    print(f"  [ReWOO plan] {len(plan)} steps: {[p['tool_name'] for p in plan]}")

    # Step 2: Execute all steps (could be async/parallel in production)
    tool_map = {t.name: t for t in TOOLS}
    results: dict[str, str] = {}
    start = time.perf_counter()
    for step in plan:
        tool_fn = tool_map.get(step["tool_name"])
        if tool_fn:
            results[step["result_var"]] = tool_fn.invoke(step["arguments"])
    elapsed = time.perf_counter() - start
    print(f"  [ReWOO execute] {elapsed:.3f}s (sequential; async would be faster)")

    # Step 3: Solve
    evidence = "\n".join(f"{k}: {v}" for k, v in results.items())
    answer = (SOLVE_PROMPT | llm | StrOutputParser()).invoke(
        {"question": question, "evidence": evidence}
    )
    return answer


# ---------------------------------------------------------------------------
# DEMO — compare the two patterns on the same question
# ---------------------------------------------------------------------------

QUESTION = (
    "For the customer-api service: what is its worst incident, "
    "what is the SLA budget for that severity, and who is on-call?"
)

if __name__ == "__main__":
    print_primm_header(
        title="14 — ReACT vs ReWOO Agent Architectures",
        subgoals=[
            "Run ReACT sequential observe -> decide -> act loop",
            "Run ReWOO plan-all-upfront -> execute -> synthesise flow",
            "Contrast latency & dependency trade-offs between sequential and parallel plans",
        ],
        predict_questions=[
            "Why can ReWOO execute search_incidents_by_service and get_on_call_team concurrently?",
            "When does ReACT beat ReWOO despite needing more LLM round-trips?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic ReACT & ReWOO trace]\n")
    print("=" * 60)
    print("QUESTION:", QUESTION)
    print()

    # ReACT
    print("--- ReACT (sequential, tool calls decided one at a time) ---")
    react = build_react_agent()
    t0 = time.perf_counter()
    react_result = react.invoke({"messages": [HumanMessage(content=QUESTION)]})
    react_time = time.perf_counter() - t0
    ai_msgs = [m for m in react_result["messages"] if isinstance(m, AIMessage) and not m.tool_calls]
    print(f"Answer: {ai_msgs[-1].content if ai_msgs else 'No answer'}")
    print(f"Time: {react_time:.2f}s")

    print()

    # ReWOO
    print("--- ReWOO (plan all tools upfront, then execute) ---")
    t0 = time.perf_counter()
    rewoo_answer = run_rewoo(QUESTION)
    rewoo_time = time.perf_counter() - t0
    print(f"Answer: {rewoo_answer}")
    print(f"Time: {rewoo_time:.2f}s")

    print()
    print("Key difference:")
    print("  ReACT: tool calls are decided one at a time, each observation informs the next.")
    print("  ReWOO: all tool calls planned upfront → can execute in parallel → lower latency.")
    print("  ReACT is better when later steps depend on earlier results.")
    print("  ReWOO is better when steps are independent.")
