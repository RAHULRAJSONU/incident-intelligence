"""
EXERCISE 06: LangGraph Tool Dispatch, Conditional Fan-Out & Step Bounds
=======================================================================
PRIMM — Predict BEFORE running:
  1. What happens if a LangGraph cyclic tool-calling loop has no `max_steps` ceiling?
  2. Why does `route_after_triage` check BOTH `task_type` AND fix/prevent keywords
     before dispatching parallel fan-out?
  3. Why should a tool dispatcher catch unknown tool names and return a clean observation
     instead of crashing the entire graph turn?

Run productive-failure demo:
  uv run python learn/exercises/ex06_langgraph_and_tools.py

Verify your TODO implementations:
  uv run python learn/exercises/ex06_langgraph_and_tools.py --check
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learn._common import print_primm_header

FAN_OUT_TRIGGERS = ("fix", "prevent", "resolve", "mitigate", "how to")


def demo_productive_failure() -> None:
    print_primm_header(
        "EX06 — Tool Allowlists, Parallel Fan-Out & Graph Step Guards",
        subgoals=[
            "Subgoal 1: Dispatch tool calls strictly via an explicit allowlist dict",
            "Subgoal 2: Trigger conditional single vs parallel fan-out routes",
            "Subgoal 3: Terminate agent loops cleanly when `step >= max_steps`",
        ],
        predict_questions=[
            "Why must fan-out merge specialist outputs with an append reducer instead of overwriting?",
            "Why should unknown tool requests return an error string rather than executing eval/getattr?",
        ],
    )
    print("Failure: unguarded cyclic graphs spin forever when a tool keeps returning empty hits.")
    print("Implement TODOs 1..3 below, then run with `--check`.")


# ---------------------------------------------------------------------------
# TODO 1: Safe allowlisted tool dispatcher
# ---------------------------------------------------------------------------
def dispatch_tool_call(
    tool_name: str,
    args: dict[str, Any],
    allowed_tools: dict[str, Callable[..., str]],
) -> str:
    """
    If `tool_name` is not in `allowed_tools`, return f"[ERROR] Unknown tool: {tool_name}".
    Otherwise invoke `allowed_tools[tool_name](**args)` and return the string result.
    """
    raise NotImplementedError("TODO 1: implement allowlisted tool dispatcher")


# ---------------------------------------------------------------------------
# TODO 2: Conditional triage routing with parallel fan-out
# ---------------------------------------------------------------------------
def route_after_triage(task_type: str, query: str) -> str | list[str]:
    """
    If `task_type == "root_cause"` and any keyword in `FAN_OUT_TRIGGERS` appears in
    `query.lower()`, return `["rootcause_node", "remediation_node"]`.
    Otherwise map:
      "root_cause"  -> "rootcause_node"
      "remediation" -> "remediation_node"
      "runbook"     -> "runbook_node"
      "statistics"  -> "statistics_node"
    Default unknown task_type to `"rootcause_node"`.
    """
    raise NotImplementedError("TODO 2: implement single/fan-out conditional router")


# ---------------------------------------------------------------------------
# TODO 3: Graph termination guard
# ---------------------------------------------------------------------------
def should_continue_loop(has_tool_calls: bool, step_count: int, max_steps: int = 4) -> str:
    """
    Return `"tools"` ONLY if `has_tool_calls` is True AND `step_count < max_steps`;
    otherwise return `"end"`.
    """
    raise NotImplementedError("TODO 3: enforce max_steps loop bound")


def run_checks(
    dispatch_fn: Callable[[str, dict[str, Any], dict[str, Callable[..., str]]], str] = dispatch_tool_call,
    route_fn: Callable[[str, str], str | list[str]] = route_after_triage,
    guard_fn: Callable[[bool, int, int], str] = should_continue_loop,
) -> None:
    registry = {"get_sla": lambda severity: f"{severity}: 15m"}
    assert dispatch_fn("get_sla", {"severity": "SEV-1"}, registry) == "SEV-1: 15m"
    err = dispatch_fn("rm_rf", {}, registry)
    assert "Unknown tool" in err

    assert route_fn("root_cause", "Why did INC-1001 happen?") == "rootcause_node"
    assert route_fn("root_cause", "Why did INC-1001 happen and how do we prevent it?") == [
        "rootcause_node",
        "remediation_node",
    ]
    assert route_fn("runbook", "Give me RB-2001") == "runbook_node"
    assert route_fn("other", "anything") == "rootcause_node"

    assert guard_fn(True, 2, 4) == "tools"
    assert guard_fn(True, 4, 4) == "end"
    assert guard_fn(False, 1, 4) == "end"
    print("[PASS] EX06 checks passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_checks()
    else:
        demo_productive_failure()
