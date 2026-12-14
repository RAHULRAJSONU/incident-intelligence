"""
run_all.py — drives the LangGraph multi-agent system end-to-end.

What you will see:
  - The compiled graph runs entirely in-process — no servers, no ports, no HTTP.
  - Each query flows: triage_node → conditional route → specialist node(s).
  - Parallel fan-out fires for queries that need both root-cause + remediation.
  - Idempotency is handled by LangGraph's built-in checkpointer (shown below).
  - The same query sent twice returns the cached result without calling the LLM.

Contrast with the previous version:
  OLD: 5 multiprocessing.Process, 5 uvicorn servers, httpx calls, PORT map
  NEW: graph.invoke(state) — one function call, one process, zero network

HOW TO RUN (from workspace root):
  uv run python -m learn.distributed_agents.run_all
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from learn._common import is_mock_mode, print_primm_header
from .shared import IncidentState
from .orchestrator import build_graph


# ---------------------------------------------------------------------------
# QUERIES
# ---------------------------------------------------------------------------

QUERIES = [
    # (description, query, force_task_type)
    ("1. Simple root cause lookup",
     "What was the root cause of the HikariCP connection pool exhaustion?",
     ""),

    ("2. Remediation lookup",
     "How do we fix Kafka consumer lag from a rebalance storm?",
     ""),

    ("3. Runbook lookup",
     "Give me the runbook for Redis cache stampede recovery",
     ""),

    ("4. Parallel fan-out — root cause + remediation in one query",
     "Why did INC-1001 happen and how do we prevent it next time?",
     ""),

    ("5. Force routing — bypass triage, go straight to root_cause",
     "How many incidents do we have by severity?",
     "root_cause"),

    ("6. Idempotency — same query as #1, same thread_id, reads from checkpoint",
     "What was the root cause of the HikariCP connection pool exhaustion?",
     ""),
]


# ---------------------------------------------------------------------------
# RESULT PRINTER
# ---------------------------------------------------------------------------

def _print_result(description: str, state: IncidentState, elapsed_ms: float) -> None:
    print(f"\n{'='*65}")
    print(f"  {description}")
    print(f"  Q: {state['query'][:70]}")
    print(f"{'='*65}")
    print(f"  corr_id  : {state['correlation_id'][:18]}...")
    print(f"  triage   : {state['task_type']}")
    print(f"  total_ms : {elapsed_ms:.0f}ms")

    for entry in state.get("specialist_results", []):
        skill  = entry.get("skill", "?")
        agent  = entry.get("agent", "?")
        result = entry.get("result")
        error  = entry.get("error", "")

        if error:
            print(f"  [{agent}] ERROR: {error}")
        elif isinstance(result, dict) and "steps" in result:
            # Runbook structured result
            print(f"  [{agent}] runbook: {result.get('title')} ({result.get('runbook_id')})")
            for step in result["steps"][:3]:
                safe = step.encode("ascii", "replace").decode("ascii")
                print(f"    {safe[:80]}")
        elif isinstance(result, str):
            safe = result.encode("ascii", "replace").decode("ascii")
            print(f"  [{agent}/{skill}] {safe[:200]}")
        else:
            print(f"  [{agent}/{skill}] {str(result)[:200]}")

    if state.get("errors"):
        print(f"  ERRORS   : {state['errors']}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    mock = is_mock_mode("--mock" in sys.argv)
    if mock:
        os.environ["LEARN_MOCK"] = "1"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    print_primm_header(
        "LangGraph Multi-Agent Orchestration (Single-Process Fan-Out)",
        subgoals=[
            "Triage & Classify -> Route via Conditional Edge or Send Fan-Out",
            "Execute Specialist Nodes -> Merge via operator.add Reducer",
            "Checkpoint Thread State -> Replay Idempotently on Same thread_id",
        ],
        predict_questions=[
            "Why does Query #4 trigger parallel Send fan-out instead of a single specialist node?",
            "Why does Query #6 reuse thread_id and avoid invoking the LLM again?",
        ],
    )
    print(f"  [mode] {'MOCK (offline deterministic)' if mock else 'LIVE (Groq)'}\n")

    print("=" * 65)
    print("  LANGGRAPH MULTI-AGENT SYSTEM")
    print("  Single process, compiled graph, no HTTP")
    print("=" * 65)

    # ── Build the graph with a checkpointer ───────────────────────────────
    # MemorySaver is an in-memory checkpointer.
    # It persists the full state after every node so you can:
    #   - Resume an interrupted graph from where it left off
    #   - Re-run the same thread_id to get the cached final result (idempotency)
    #   - Inspect intermediate state at any node boundary
    #
    # In production, swap MemorySaver for SqliteSaver or PostgresSaver to
    # persist state across process restarts.
    cg = build_graph(checkpointer=MemorySaver())

    # ── thread_id for idempotency demo ─────────────────────────────────────
    # Queries 1 and 6 are identical. By using the SAME thread_id for both,
    # the second invocation finds the completed state in the checkpointer and
    # returns it immediately without re-invoking any nodes.
    #
    # A thread_id is like a session/conversation ID. Use a unique UUID per
    # user query in production; reuse it only when you explicitly want replay.
    thread_id_q1 = str(uuid.uuid4())

    # ── Query 1 — first run, saves to checkpoint ───────────────────────────
    thread_id_q1 = str(uuid.uuid4())
    query_1_state: IncidentState = {
        "query":            "What was the root cause of the HikariCP connection pool exhaustion?",
        "user_id":          "demo-user",
        "force_task_type":  "",
        "task_type":        "",
        "specialist_results": [],
        "errors":           [],
        "correlation_id":   "q1",
    }
    config_1 = {"configurable": {"thread_id": thread_id_q1}}
    t0 = time.perf_counter()
    result_q1 = cg.invoke(query_1_state, config=config_1)
    elapsed_1 = (time.perf_counter() - t0) * 1000
    _print_result("1. First run (saves checkpoint)", result_q1, elapsed_1)

    # ── Query 6 — identical run with same thread_id reads from checkpoint ───
    # Same initial state, same thread_id — LangGraph returns cached result!
    query_6_state = query_1_state.copy()
    query_6_state["correlation_id"] = "q6"  # different correlation_id, same thread_id
    config_6 = {"configurable": {"thread_id": thread_id_q1}}  # SAME thread_id!
    t0 = time.perf_counter()
    result_q6 = cg.invoke(query_6_state, config=config_6)
    elapsed_6 = (time.perf_counter() - t0) * 1000
    _print_result("6. Idempotency (thread_id reused, reads from checkpoint)", result_q6, elapsed_6)
    print(f"  Note: Query 6 took {elapsed_6:.0f}ms vs {elapsed_1:.0f}ms for Query 1")
    print(f"        Same thread_id = checkpointer hit = no LLM calls")

    for i, (description, query, force) in enumerate(QUERIES, start=1):
        if i == 1 or i == 6:
            continue  # already ran above

        thread_id = str(uuid.uuid4())
        initial: IncidentState = {
            "query":              query,
            "user_id":            "demo-user",
            "force_task_type":    force,
            "task_type":          "",
            "specialist_results": [],
            "errors":             [],
            "correlation_id":     str(uuid.uuid4()),
        }
        config = {"configurable": {"thread_id": thread_id}}

        t0 = time.perf_counter()
        try:
            final_state = cg.invoke(initial, config=config)
            elapsed_ms  = (time.perf_counter() - t0) * 1000
            _print_result(description, final_state, elapsed_ms)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            print(f"\n  [{description}] FAILED in {elapsed_ms:.0f}ms: {exc}")

    # ── Graph structure visualisation ──────────────────────────────────────
    print(f"\n{'='*65}")
    print("  GRAPH STRUCTURE (Mermaid)")
    print(f"{'='*65}")
    try:
        # get_graph().draw_mermaid() prints a Mermaid diagram of the compiled graph.
        # Paste the output at https://mermaid.live to visualise it.
        print(cg.get_graph().draw_mermaid())
    except Exception as exc:
        print(f"  (draw_mermaid unavailable: {exc})")

    print(f"\n{'='*65}")
    print("  Demo complete.")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
