"""
rootcause_agent.py — LangGraph node

Performs deep root-cause analysis against the incident knowledge base.

LangGraph role:
  Called either as the primary specialist (when triage returns "root_cause")
  or as one branch of a parallel Send fan-out when the query asks both
  "why did this happen?" and "how do we fix it?".

  Returns a partial state update that the operator.add reducer on
  specialist_results appends to — it does NOT overwrite the list,
  so a parallel remediation result coexists alongside this one.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .agent_base import create_chat_model, node_result, node_error, traced_llm_invoke
from .shared import IncidentState, ROOTCAUSE_KNOWLEDGE

# ---------------------------------------------------------------------------
# LLM chain
# ---------------------------------------------------------------------------
_llm = create_chat_model()

_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a senior SRE root-cause analyst.\n"
     "Provide a structured root cause analysis based ONLY on the context.\n"
     "Format: 1) Direct cause  2) Contributing factors  3) Timeline summary.\n"
     "Be precise and cite incident IDs. Max 4 sentences total."
    ),
    ("human", "Knowledge base:\n{knowledge}\n\nQuery: {query}"),
])

_chain = _PROMPT | _llm | StrOutputParser()

# Fallback when LLM fails
_FALLBACK = "[DEGRADED] LLM unavailable — please check the incident dashboard manually."

# ---------------------------------------------------------------------------
# NODE FUNCTION
# ---------------------------------------------------------------------------

def rootcause_node(state: IncidentState) -> dict:
    """
    LangGraph node: returns root-cause analysis as a specialist_results entry.

    state["query"] comes from the original user input, threaded through
    every node unchanged (the state is immutable from the node's perspective —
    nodes return *updates*, they don't mutate state in place).
    """
    query = state["query"]
    print(f"  [rootcause] analysing: {query[:60]}")

    inputs = {"knowledge": ROOTCAUSE_KNOWLEDGE, "query": query}

    try:
        answer = traced_llm_invoke(_chain, inputs, _FALLBACK)
        print(f"  [rootcause] done: {answer[:60]}")
        return node_result("rootcause-agent", "root_cause", answer)
    except Exception as exc:
        print(f"  [rootcause] ERROR: {exc}")
        return node_error("rootcause-agent", "root_cause", str(exc))
