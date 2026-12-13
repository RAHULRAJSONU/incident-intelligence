"""
orchestrator.py — LangGraph multi-agent graph

Replaces the FastAPI + httpx orchestrator with a compiled LangGraph StateGraph.

GRAPH TOPOLOGY
==============

    [START]
       │
       ▼
   triage_node          ← classifies query into task_type
       │
       ▼  (conditional_edge: route_after_triage)
       ├──► rootcause_node     (task_type == "root_cause", no fan-out keywords)
       ├──► remediation_node   (task_type == "remediation")
       ├──► runbook_node       (task_type == "runbook")
       ├──► statistics_node    (task_type == "statistics")
       │
       └──► [Send fan-out]     (task_type == "root_cause" AND query has fix keywords)
               ├── Send("rootcause_node",  state)   ┐ run in parallel
               └── Send("remediation_node", state)  ┘
       │
       ▼
    [END]

KEY LANGGRAPH CONCEPTS SHOWN HERE
==================================

StateGraph
  The graph builder. You add nodes (callables) and edges (routing rules),
  then call .compile() to get a runnable object.

TypedDict state  (IncidentState in shared.py)
  The single data structure that flows through every node.
  Nodes receive the full state and return a *partial update* (a dict).
  LangGraph merges the partial update back into the state before passing
  it to the next node.

Annotated fields with reducers  (operator.add on specialist_results / errors)
  When multiple parallel branches write to the same key, LangGraph calls
  the reducer to merge them. operator.add on a list means append, not replace.
  Without this, the second parallel node would overwrite the first's result.

add_conditional_edges
  Maps the return value of a "router" function to the next node name(s).
  The router reads state and returns either a string (single next node) or
  a list of Send objects (parallel fan-out).

Send
  Dispatches a node with a *specific state snapshot* rather than the
  shared state. Used here to run rootcause_node and remediation_node in
  parallel, each receiving the same query.

compile()
  Validates the graph (no orphan nodes, all edge targets exist) and returns
  a CompiledStateGraph. Call .invoke() or .ainvoke() on it to run a query.

LangSmith tracing
  Set LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY in .env.
  Every node invocation is automatically captured as a child run under
  the top-level graph run — no extra code needed.
"""
from __future__ import annotations

import uuid
from typing import Any

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from .shared import IncidentState
from .triage_agent     import triage_node
from .rootcause_agent  import rootcause_node
from .remediation_agent import remediation_node
from .runbook_agent    import runbook_node


# ---------------------------------------------------------------------------
# STATISTICS NODE — stub (no LLM agent in this demo, shows graceful missing)
# ---------------------------------------------------------------------------

def statistics_node(state: IncidentState) -> dict:
    """
    Placeholder for a statistics agent not yet implemented.
    Returns a friendly degraded message rather than crashing the graph.
    Shows how to handle the case where a triage category has no specialist yet.
    """
    print("  [statistics] no specialist implemented yet — returning stub")
    return {
        "specialist_results": [{
            "agent":  "statistics-agent",
            "skill":  "statistics",
            "result": "Statistics agent not yet implemented. "
                      "Check the incident dashboard for counts.",
            "error":  "",
        }]
    }


# ---------------------------------------------------------------------------
# ROUTER — the conditional edge function
# ---------------------------------------------------------------------------

_FAN_OUT_TRIGGERS = {"fix", "prevent", "resolve", "mitigate", "how to"}


def route_after_triage(state: IncidentState) -> str | list[Send]:
    """
    Called by LangGraph after triage_node completes.

    Returns either:
      - A string   → name of the single next node to run.
      - list[Send] → multiple nodes to run in PARALLEL, each with a copy
                     of the current state.

    Fan-out condition:
      If triage classified the query as "root_cause" AND the query contains
      a fix/prevention keyword, dispatch BOTH rootcause_node and
      remediation_node concurrently via Send.

    Why Send instead of parallel edges?
      A regular parallel edge sends the same live state object to both nodes.
      Send lets you give each branch a *specific* state snapshot — useful when
      branches need different inputs. Here both branches get the full state,
      but Send is still the correct primitive for conditional parallelism.

    The returned strings must exactly match node names registered with
    add_node() below.
    """
    task_type = state.get("task_type", "root_cause")
    query     = state.get("query", "").lower()

    # Parallel fan-out: root cause query that also asks how to fix things
    if task_type == "root_cause" and any(w in query for w in _FAN_OUT_TRIGGERS):
        print(f"  [router] fan-out → rootcause_node + remediation_node (parallel)")
        return [
            Send("rootcause_node",   state),
            Send("remediation_node", state),
        ]

    # Also fan out if the query explicitly mentions "runbook"
    if task_type == "root_cause" and "runbook" in query:
        print(f"  [router] fan-out → rootcause_node + runbook_node (parallel)")
        return [
            Send("rootcause_node", state),
            Send("runbook_node",   state),
        ]

    # Single specialist routing
    routing: dict[str, str] = {
        "root_cause":  "rootcause_node",
        "remediation": "remediation_node",
        "runbook":     "runbook_node",
        "statistics":  "statistics_node",
    }
    target = routing.get(task_type, "rootcause_node")
    print(f"  [router] route → {target}")
    return target


# ---------------------------------------------------------------------------
# GRAPH CONSTRUCTION
# ---------------------------------------------------------------------------

def build_graph(checkpointer: Any = None) -> Any:
    """
    Builds and compiles the incident-intelligence multi-agent graph.

    Parameters
    ----------
    checkpointer : optional
        A LangGraph checkpointer (e.g. MemorySaver, SqliteSaver).
        When provided, the graph persists state after every node so the same
        thread_id can be re-invoked to replay from the last checkpoint.
        When None (default), the graph runs stateless — suitable for tests
        and single-shot queries.

    Returns a CompiledStateGraph that accepts IncidentState as input.

    Call once at application startup and reuse the compiled graph for all queries.
    Compilation validates the graph structure — orphan nodes and broken edges
    are caught here, not at query time.
    """
    builder = StateGraph(IncidentState)

    # ── Add nodes ──────────────────────────────────────────────────────────
    # Each node is a plain Python function: (state) -> dict
    builder.add_node("triage_node",      triage_node)
    builder.add_node("rootcause_node",   rootcause_node)
    builder.add_node("remediation_node", remediation_node)
    builder.add_node("runbook_node",     runbook_node)
    builder.add_node("statistics_node",  statistics_node)

    # ── Add edges ──────────────────────────────────────────────────────────
    # START → triage (always the first node)
    builder.add_edge(START, "triage_node")

    # triage → specialist(s) via conditional routing
    # route_after_triage returns either a node name string or list[Send]
    builder.add_conditional_edges(
        "triage_node",
        route_after_triage,
        # Path map: tells LangGraph which node names are possible targets.
        # Required when the router can return strings; not needed for Send-only.
        {
            "rootcause_node":   "rootcause_node",
            "remediation_node": "remediation_node",
            "runbook_node":     "runbook_node",
            "statistics_node":  "statistics_node",
        },
    )

    # All specialist nodes go straight to END — no post-processing node needed
    # because the state accumulates results via the operator.add reducer.
    for node in ["rootcause_node", "remediation_node", "runbook_node", "statistics_node"]:
        builder.add_edge(node, END)

    # compile() validates topology and returns a runnable graph
    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# MODULE-LEVEL COMPILED GRAPH — import and use directly
# ---------------------------------------------------------------------------
# Built once at import time. The LangGraph compiler validates the graph
# structure here so any wiring errors surface immediately on import.
graph = build_graph()


# ---------------------------------------------------------------------------
# CONVENIENCE RUNNER
# ---------------------------------------------------------------------------

def run_query(
    query:           str,
    user_id:         str = "anonymous",
    force_task_type: str = "",
) -> IncidentState:
    """
    Runs a single query through the compiled graph and returns the final state.

    Usage:
        from learn.distributed_agents.orchestrator import run_query
        result = run_query("Why did INC-1001 happen and how do we fix it?")
        for r in result["specialist_results"]:
            print(r["skill"], r["result"])
    """
    initial_state: IncidentState = {
        "query":            query,
        "user_id":          user_id,
        "force_task_type":  force_task_type,
        "task_type":        "",
        "specialist_results": [],
        "errors":           [],
        "correlation_id":   str(uuid.uuid4()),
    }
    return graph.invoke(initial_state)
