"""
triage_agent.py — LangGraph node

Classifies the user query into one of:
  root_cause | remediation | runbook | statistics

LangGraph role:
  This is the FIRST node in the graph. It receives the initial state
  (query, user_id, force_task_type) and writes task_type back to state.
  The orchestrator's conditional edge reads state["task_type"] to decide
  which specialist node(s) to call next.

Why a plain function and not a class?
  LangGraph nodes must be callables with the signature:
      def node(state: StateType) -> dict
  A module-level function satisfies this directly. The LLM chain is built
  once at import time and captured in the closure — same behaviour as a
  class attribute, but simpler.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .agent_base import create_chat_model, node_error
from .shared import IncidentState

# ---------------------------------------------------------------------------
# LLM chain — built once at import, reused for every invocation
# ---------------------------------------------------------------------------
_llm = create_chat_model()

_PROMPT = ChatPromptTemplate.from_messages([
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

_chain = _PROMPT | _llm | StrOutputParser()

_VALID = {"root_cause", "remediation", "runbook", "statistics"}

# ---------------------------------------------------------------------------
# Fallback response when LLM fails
# ---------------------------------------------------------------------------
_FALLBACK = "root_cause"

# ---------------------------------------------------------------------------
# NODE FUNCTION
# ---------------------------------------------------------------------------

def triage_node(state: IncidentState) -> dict:
    """
    LangGraph node: classifies the query and writes task_type to state.

    If force_task_type is set on the input, the LLM is skipped entirely —
    the caller already knows where to route. This is useful for testing
    individual specialist agents without paying for a triage LLM call.

    Returns a partial state update — only the keys present here are merged
    into state; everything else is left unchanged.
    """
    # Honour explicit override — no LLM call needed
    forced = state.get("force_task_type", "")
    if forced and forced in _VALID:
        print(f"  [triage] FORCED task_type={forced}")
        return {"task_type": forced}

    query = state["query"]
    print(f"  [triage] classifying: {query[:60]}")

    try:
        raw = _chain.invoke({"query": query})
        token = raw.strip().lower().split()[0] if raw.strip() else ""
        task_type = token if token in _VALID else _FALLBACK
    except Exception as exc:
        print(f"  [triage] LLM error ({exc}), defaulting to {_FALLBACK}")
        task_type = _FALLBACK

    print(f"  [triage] → {task_type}")
    return {"task_type": task_type}
