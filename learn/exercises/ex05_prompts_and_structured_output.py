"""
EXERCISE 05: Grounded Prompts, Structured Output & Citation Verification
========================================================================
PRIMM — Predict BEFORE running:
  1. Why can an LLM hallucinate facts on an out-of-domain question even at temperature=0?
  2. Why does `.with_structured_output(Schema)` eliminate brittle JSON regex parsing?
  3. What happens if an LLM writes "[99]" when only 2 chunks were retrieved?

Run productive-failure demo:
  uv run python learn/exercises/ex05_prompts_and_structured_output.py

Verify your TODO implementations:
  uv run python learn/exercises/ex05_prompts_and_structured_output.py --check
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable, Sequence

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learn._common import get_chat_model, print_primm_header


class IncidentRecord(BaseModel):
    incident_id: str = Field(..., description="Incident identifier such as INC-1001")
    severity: str = Field(..., description="Severity level such as SEV-1")
    root_cause: str = Field(..., description="Concise direct cause")
    services_affected: list[str] = Field(default_factory=list)


def demo_productive_failure() -> None:
    """Show how ungrounded prompts and raw JSON strings break downstream consumers."""
    print_primm_header(
        "EX05 — Grounded Prompts, Structured Output & Citations",
        subgoals=[
            "Subgoal 1: Enforce strict negative constraints inside ChatPromptTemplate",
            "Subgoal 2: Bind Pydantic schemas via .with_structured_output(IncidentRecord)",
            "Subgoal 3: Validate [n] citations against the retrieved chunk slice",
        ],
        predict_questions=[
            "Why must both context AND question variables be cleanly separated in the prompt?",
            "Why should out-of-range citation indices like [99] be stripped instead of trusted?",
        ],
    )
    print("Failure 1 (unconstrained prompt): skips 'Not found in provided context.' invariant.")
    print("Failure 2 (free-form string output): markdown fences ```json break json.loads().")
    print("Failure 3 (unverified citations): answer cites [99] when only 2 evidence chunks exist.")
    print("\nImplement TODOs 1..3 below, then run with `--check`.")


# ---------------------------------------------------------------------------
# TODO 1: Build strict grounded prompt template
# ---------------------------------------------------------------------------
def build_grounded_prompt() -> ChatPromptTemplate:
    """
    Return a ChatPromptTemplate with:
      - system message requiring answers ONLY from Context and exact fallback:
        "Not found in provided context."
      - human message containing "Context:\n{context}\n\nQuestion: {question}"
    """
    raise NotImplementedError("TODO 1: build strict ChatPromptTemplate with negative constraint")


# ---------------------------------------------------------------------------
# TODO 2: Structured output extraction chain
# ---------------------------------------------------------------------------
def extract_incident_record(raw_text: str) -> IncidentRecord:
    """
    Invoke `get_chat_model(mock=True).with_structured_output(IncidentRecord)`
    on `raw_text` and validate the returned IncidentRecord instance.
    """
    raise NotImplementedError("TODO 2: extract validated IncidentRecord using structured output")


# ---------------------------------------------------------------------------
# TODO 3: Validate inline [n] citations against retrieved chunks
# ---------------------------------------------------------------------------
def verify_citations(answer: str, chunks: Sequence[str]) -> tuple[list[int], list[int]]:
    """
    Scan `answer` for `[n]` markers (1-indexed).
    Return `(valid_1based_indices, invalid_1based_indices)` deduplicated in order of appearance.
    """
    raise NotImplementedError("TODO 3: separate in-range valid [n] citations from hallucinated ones")


def run_checks(
    prompt_fn: Callable[[], ChatPromptTemplate] = build_grounded_prompt,
    extract_fn: Callable[[str], IncidentRecord] = extract_incident_record,
    verify_fn: Callable[[str, Sequence[str]], tuple[list[int], list[int]]] = verify_citations,
) -> None:
    prompt = prompt_fn()
    rendered = prompt.format(
        context="INC-1001: HikariCP pool exhausted.",
        question="What is the capital of France?",
    )
    assert "Not found in provided context." in rendered
    llm = get_chat_model(mock=True)
    abstain_resp = (prompt | llm).invoke(
        {"context": "INC-1001: HikariCP pool exhausted.", "question": "What is the capital of France?"}
    ).content
    assert "not found" in abstain_resp.lower()

    rec = extract_fn("INC-1001 SEV-1 on customer-api: unindexed query saturated HikariCP (46 min).")
    assert isinstance(rec, IncidentRecord)
    assert rec.incident_id == "INC-1001"
    assert rec.severity == "SEV-1"

    valid, invalid = verify_fn("Root cause [1], mitigated via [2], see also [99] and [1].", ["chunk A", "chunk B"])
    assert valid == [1, 2], f"Expected [1, 2], got {valid}"
    assert invalid == [99], f"Expected [99], got {invalid}"
    print("[PASS] EX05 checks passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_checks()
    else:
        demo_productive_failure()
