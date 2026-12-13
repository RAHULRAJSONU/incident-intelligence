"""
agent_base.py — LangGraph node helpers shared by all specialist agents.

In the LangGraph model a "node" is just a Python function:
    def node(state: IncidentState) -> dict:   # returns a partial state update
        ...

This module provides:
  - create_chat_model()   self-contained LLM factory (no src/ dependency)
  - node_result()         helper to build a uniform specialist_results entry
  - node_error()          helper to build an error entry that uses the reducer
  - traced_llm_invoke()   wrapper for LangSmith tracing + graceful fallback

Why no base class?
  LangGraph nodes are plain functions — there is nothing to subclass.
  Shared behaviour lives in module-level helpers instead.
"""
from __future__ import annotations

import os
from typing import Any

from langchain_core.prompts import BasePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tracers.context import tracing_v2_enabled
from langsmith import Client as LangSmithClient
from langsmith import traceable

from langchain_groq import ChatGroq
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# SELF-CONTAINED LLM FACTORY
# ---------------------------------------------------------------------------

class _Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    groq_api_key: SecretStr = SecretStr("placeholder")
    groq_model:   str       = "llama-3.3-70b-versatile"


def create_chat_model() -> ChatGroq:
    """
    Returns a ChatGroq LLM instance loaded from .env.
    Call once per agent module at import time and reuse the instance.
    """
    s = _Settings()
    return ChatGroq(
        api_key     = s.groq_api_key.get_secret_value(),
        model       = s.groq_model,
        temperature = 0,
        max_retries = 2,
    )


# ---------------------------------------------------------------------------
# STATE UPDATE HELPERS
# ---------------------------------------------------------------------------

def node_result(agent: str, skill: str, result: Any) -> dict:
    """
    Returns the partial state dict a specialist node should return on success.

    specialist_results uses operator.add as its reducer, so returning
      {"specialist_results": [{"agent": ..., "skill": ..., "result": ...}]}
    *appends* one entry to the list rather than replacing the whole list.
    That is what makes parallel fan-out work: two nodes both append to
    specialist_results and both entries survive in the final state.
    """
    return {
        "specialist_results": [
            {"agent": agent, "skill": skill, "result": result, "error": ""}
        ]
    }


def node_error(agent: str, skill: str, error: str) -> dict:
    """
    Returns the partial state dict a specialist node should return on failure.
    Writes to both specialist_results (so callers can see which agent failed)
    and errors (which the orchestrator surfaces to the user).
    Both fields use operator.add, so they append rather than overwrite.
    """
    return {
        "specialist_results": [
            {"agent": agent, "skill": skill, "result": None, "error": error}
        ],
        "errors": [f"{agent}: {error}"],
    }


# ---------------------------------------------------------------------------
# GRACEFUL LLM INVOCATION WITH TRACING AND FALLBACK
# ---------------------------------------------------------------------------

@traceable(name="llm-call", run_type="llm")
def traced_llm_invoke(chain_or_prompt, inputs: dict, fallback: str) -> str:
    """
    Invokes a LangChain chain or prompt chain with:
      - LangSmith tracing (if env vars are set)
      - Graceful fallback on error (returns fallback, never raises)
      - Logging of any errors

    Parameters
    ----------
    chain_or_prompt : LangChain chain or ChatPromptTemplate
        If it's a prompt template (has .invoke), invoke directly.
        If it's a compiled chain (has .invoke), use that.
    inputs : dict
        The input dict to pass to the LLM.
    fallback : str
        String to return if the LLM call fails.

    Returns the LLM output string or the fallback on failure.
    """
    try:
        # If inputs is a dict, we need to invoke with that dict
        if hasattr(chain_or_prompt, 'invoke'):
            # Either a ChatPromptTemplate (needs dict) or a compiled chain
            return chain_or_prompt.invoke(inputs)
        raise AttributeError("chain_or_prompt has no invoke method")
    except Exception as exc:
        print(f"  [llm-call] ERROR: {exc}")
        return fallback


def llm_chain_invoke(
    llm,                   # ChatGroq instance
    prompt_template,       # ChatPromptTemplate
    inputs: dict,          # dict with keys matching prompt template variables
    fallback: str,         # return on failure
    agent_id: str = "agent",
) -> str:
    """
    Creates a chain and invokes it with tracing + fallback.
    """
    chain = prompt_template | llm | StrOutputParser()
    return traced_llm_invoke(chain, inputs, fallback)
