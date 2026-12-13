"""
runbook_agent.py — LangGraph node

Returns the matching runbook steps for a problem. No LLM needed — pure lookup.
Demonstrates that not every node in a LangGraph needs to call an LLM.

LangGraph role:
  Called as the primary specialist when triage → "runbook", or as a
  parallel Send branch when the query mentions "runbook" alongside another intent.
"""
from __future__ import annotations

from .agent_base import node_result, node_error
from .shared import IncidentState, RUNBOOKS

# ---------------------------------------------------------------------------
# KEYWORD LOOKUP (no LLM)
# ---------------------------------------------------------------------------

def _find_runbook(query: str) -> tuple[str, dict] | None:
    q = query.lower()
    best_score, best = 0, None
    for rb_id, rb in RUNBOOKS.items():
        score = sum(1 for kw in rb["keywords"] if kw in q)
        if score > best_score:
            best_score, best = score, (rb_id, rb)
    return best

# ---------------------------------------------------------------------------
# NODE FUNCTION
# ---------------------------------------------------------------------------

def runbook_node(state: IncidentState) -> dict:
    """
    LangGraph node: keyword-scores the query against the runbook catalogue
    and returns the best match.

    No LLM call — this is intentional. It shows that a LangGraph node can
    be any callable: an LLM chain, a database lookup, an API call, or pure logic.
    """
    query = state["query"]
    print(f"  [runbook] looking up: {query[:60]}")

    match = _find_runbook(query)
    if match is None:
        return node_error("runbook-agent", "runbook",
                          f"No matching runbook for: {query[:60]}")

    rb_id, rb = match
    result = {"runbook_id": rb_id, "title": rb["title"], "steps": rb["steps"]}
    print(f"  [runbook] matched: {rb_id} — {rb['title']}")
    return node_result("runbook-agent", "runbook", result)
