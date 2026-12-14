"""
Production Agents 01 — LangSmith Tracing & Per-Agent Budgets
============================================================
Covers:
  - Scoped LangSmith tracing (@traceable, tracing_v2_enabled, add_feedback)
  - AgentBudget: max_tool_calls, max_tokens_out, max_retries, deadline_secs
  - llm_call_with_budget(): budget gate + exponential backoff + jitter

Run: uv run python -m learn.production_agents.01_tracing_and_budgets --mock
"""
from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tracers.context import tracing_v2_enabled
from langsmith import Client as LangSmithClient
from langsmith import traceable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import get_chat_model, is_mock_mode, print_primm_header

_ls_client: LangSmithClient | None = None


def _get_langsmith_client() -> LangSmithClient | None:
    """Return a LangSmith client only when a real key is active."""
    global _ls_client
    if is_mock_mode():
        return None
    if _ls_client is None:
        api_key = os.getenv("LANGCHAIN_API_KEY", "")
        if api_key:
            _ls_client = LangSmithClient()
    return _ls_client


@traceable(name="agent-llm-call", run_type="llm")
def traced_llm_call(chain, inputs: dict, agent_id: str, task_type: str) -> str:
    """Wrap a LangChain chain.invoke() as a named 'llm' span."""
    return chain.invoke(inputs)


def add_feedback(run_id: str, score: float, comment: str) -> None:
    """Attach a correctness score and comment to a completed LangSmith run."""
    client = _get_langsmith_client()
    if client:
        client.create_feedback(
            run_id=run_id,
            key="correctness",
            score=score,
            comment=comment,
        )
        print(f"  [langsmith] feedback recorded run_id={run_id[:8]} score={score}")


def demo_tracing_context() -> str:
    """Demonstrate scoped tracing around a classification chain (offline-safe)."""
    llm = get_chat_model()
    chain = (
        ChatPromptTemplate.from_messages(
            [
                ("system", "You classify SRE queries in one word."),
                ("human", "{query}"),
            ]
        )
        | llm
        | StrOutputParser()
    )

    if is_mock_mode() or not os.getenv("LANGCHAIN_API_KEY"):
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        result = chain.invoke({"query": "Why did INC-1001 happen?"})
        print(f"[tracing dry-run] result: {result[:60]}")
        return result

    with tracing_v2_enabled(
        project_name="incident-intelligence-prod",
        tags=["triage", "demo"],
    ):
        result = chain.invoke({"query": "Why did INC-1001 happen?"})
        print(f"[tracing live] result: {result[:60]}")
    return result


class BudgetExceeded(Exception):
    """Raised when an agent hits its tool-call or wall-clock deadline limit."""


@dataclass
class AgentBudget:
    """Tracks call count, token ceiling, retry allowance, and deadline for one task."""

    max_tool_calls: int = 5
    max_tokens_out: int = 512
    max_retries: int = 3
    deadline_secs: float = 30.0

    _calls_used: int = field(default=0, init=False, repr=False)
    _start_time: float = field(default_factory=time.monotonic, init=False, repr=False)

    def charge(self, label: str = "") -> None:
        """Charge one tool/LLM invocation; raise BudgetExceeded when exhausted."""
        self._calls_used += 1
        if self._calls_used > self.max_tool_calls:
            raise BudgetExceeded(
                f"Tool call limit reached: {self.max_tool_calls} calls (label={label!r})"
            )

    def check_deadline(self) -> None:
        """Raise BudgetExceeded if the wall-clock deadline has passed."""
        if self.deadline_secs > 0:
            elapsed = time.monotonic() - self._start_time
            if elapsed > self.deadline_secs:
                raise BudgetExceeded(
                    f"Deadline exceeded: {elapsed:.1f}s > {self.deadline_secs}s"
                )

    @property
    def calls_remaining(self) -> int:
        return max(0, self.max_tool_calls - self._calls_used)

    @property
    def elapsed_secs(self) -> float:
        return time.monotonic() - self._start_time


def llm_call_with_budget(
    chain,
    inputs: dict,
    budget: AgentBudget,
    label: str = "llm",
    agent_id: str = "agent",
    task_type: str = "",
) -> str:
    """Invoke a LangChain chain under budget, deadline, and jittered retry guards."""
    budget.charge(label)
    budget.check_deadline()

    base_wait = 0.5
    jitter = 0.3

    for attempt in range(budget.max_retries + 1):
        try:
            configured_chain = chain.with_config(
                configurable={"max_tokens": budget.max_tokens_out}
            )
            if is_mock_mode() or not os.getenv("LANGCHAIN_API_KEY"):
                return configured_chain.invoke(inputs)
            return traced_llm_call(
                configured_chain, inputs, agent_id=agent_id, task_type=task_type
            )
        except BudgetExceeded:
            raise
        except Exception as exc:
            if attempt == budget.max_retries:
                raise
            wait = base_wait * (2**attempt) + random.uniform(0, jitter)
            print(f"  [{agent_id}] LLM attempt {attempt + 1} failed ({exc}), retry in {wait:.2f}s")
            time.sleep(wait)

    raise RuntimeError("unreachable")


def demo_budget() -> None:
    """Demonstrate AgentBudget blocking runaway loops on the third call."""
    print("-- Budget Demo --")
    budget = AgentBudget(max_tool_calls=2, max_tokens_out=256, deadline_secs=30.0)
    for i in range(1, 5):
        try:
            budget.charge(label=f"step-{i}")
            print(f"  Call {i}: allowed  (remaining={budget.calls_remaining})")
        except BudgetExceeded as exc:
            print(f"  Call {i}: BLOCKED  -- {exc}")


if __name__ == "__main__":
    print_primm_header(
        title="Production Agents 01 — Tracing & AgentBudget",
        subgoals=[
            "Charge tool-call + deadline budgets BEFORE every LLM call",
            "Pass per-task max_tokens safely via chain.with_config()",
            "Gate LangSmith uploads cleanly offline / in --mock mode",
        ],
        predict_questions=[
            "Why does AgentBudget.charge() raise BudgetExceeded instead of returning False?",
            "Why pass max_tokens via .with_config() instead of mutating a shared LLM client?",
        ],
    )
    demo_budget()
    print()
    demo_tracing_context()
