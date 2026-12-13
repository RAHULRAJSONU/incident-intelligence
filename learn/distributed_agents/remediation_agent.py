"""
remediation_agent.py — LangGraph node

Suggests concrete remediation steps based on proven fixes from the knowledge base.

LangGraph role:
  Called either as the primary specialist (triage → "remediation") or as a
  parallel branch via Send when a root_cause query also asks how to fix things.

  The Send mechanism dispatches this node with its own *copy* of state.
  Both this node and rootcause_node run concurrently; their results are
  merged by the operator.add reducer on specialist_results.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .agent_base import create_chat_model, node_result, node_error, traced_llm_invoke
from .shared import IncidentState, REMEDIATION_KNOWLEDGE

# ---------------------------------------------------------------------------
# LLM chain
# ---------------------------------------------------------------------------
_llm = create_chat_model()

_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a remediation specialist. Based ONLY on the knowledge base, "
     "list 2-3 concrete actions already proven to fix this type of incident. "
     "Number each action. One sentence each. Cite the incident ID."
    ),
    ("human", "Knowledge base:\n{knowledge}\n\nQuery: {query}"),
])

_chain = _PROMPT | _llm | StrOutputParser()

# Fallback when LLM fails
_FALLBACK = "[DEGRADED] LLM unavailable — refer to the runbook for manual remediation."

# ---------------------------------------------------------------------------
# NODE FUNCTION
# ---------------------------------------------------------------------------

def remediation_node(state: IncidentState) -> dict:
    """
    LangGraph node: returns concrete remediation steps as a specialist_results entry.
    """
    query = state["query"]
    print(f"  [remediation] suggesting fixes for: {query[:60]}")

    inputs = {"knowledge": REMEDIATION_KNOWLEDGE, "query": query}

    try:
        answer = traced_llm_invoke(_chain, inputs, _FALLBACK)
        print(f"  [remediation] done: {answer[:60]}")
        return node_result("remediation-agent", "remediation", answer)
    except Exception as exc:
        print(f"  [remediation] ERROR: {exc}")
        return node_error("remediation-agent", "remediation", str(exc))
