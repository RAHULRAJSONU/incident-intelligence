"""
Interleaved Diagnostic Drills (Discrimination Practice)
=======================================================
Research insight (Dunlosky et al., 2013):
  Studying one pattern per file ("blocked practice") creates an illusion of
  mastery because you already know which solution family to reach for.
  Interleaving mixed failure symptoms trains *strategy selection*.

Run non-interactively (list all scenarios):
  uv run python learn/drills/interleaved_diagnostics.py --list

Run interactive drill:
  uv run python learn/drills/interleaved_diagnostics.py
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class DiagnosticScenario:
    id: str
    domain: str
    symptom: str
    options: tuple[str, ...]
    correct_index: int
    explanation: str
    reference_file: str


SCENARIOS: tuple[DiagnosticScenario, ...] = (
    DiagnosticScenario(
        id="D1-LEXICAL-MISS",
        domain="Retrieval",
        symptom=(
            "Engineers search for 'SQLTransientConnectionException' and 'ADR-3002', "
            "but pure vector search returns generic database tuning docs instead of INC-1001."
        ),
        options=(
            "Increase LLM temperature to 0.7",
            "Add BM25/FTS lexical search combined with dense search via RRF",
            "Switch from Pydantic v2 to raw string outputs",
            "Increase session TTL in Redis",
        ),
        correct_index=1,
        explanation=(
            "Exact error codes, IDs, and acronyms need lexical matching (BM25 / Postgres FTS); "
            "RRF merges lexical and dense ranks without score calibration."
        ),
        reference_file="learn/32_hybrid_search_bm25_rerank.py",
    ),
    DiagnosticScenario(
        id="D2-RETRY-STORM",
        domain="Resiliency",
        symptom=(
            "A slow SQL query triggers 504 timeouts at edge-gateway, which executes 5 fixed-delay "
            "retries with zero jitter, multiplying backend traffic by 4.6x."
        ),
        options=(
            "Cap retries, add exponential backoff + random jitter, and guard with a circuit breaker",
            "Lower chunk_overlap from 120 to 0",
            "Switch from RRF to MMR",
            "Enable LangSmith tracing only",
        ),
        correct_index=0,
        explanation=(
            "Synchronized fixed retries create thundering-herd amplification; capping attempts, "
            "adding jittered backoff, and opening a circuit breaker stops cascading collapse."
        ),
        reference_file="learn/20_resiliency.py",
    ),
    DiagnosticScenario(
        id="D3-MULTI-HOP",
        domain="Ontology / KG",
        symptom=(
            "Users ask 'Which runbooks cover components involved in incidents violating ADR-3002?' "
            "and top-5 vector chunks miss the indirect link."
        ),
        options=(
            "Use pure cosine similarity with top_k=50",
            "Route structured relationship queries to Knowledge Graph traversal",
            "Truncate system prompt",
            "Disable structured outputs",
        ),
        correct_index=1,
        explanation=(
            "Multi-hop entity relationships (ADR <- violates <- Incident -> causedBy -> Component <- covers <- Runbook) "
            "require explicit graph traversal rather than flat chunk similarity."
        ),
        reference_file="learn/ontology/03_hybrid_rag_with_ontology.py",
    ),
    DiagnosticScenario(
        id="D4-REDUNDANT-CONTEXT",
        domain="Retrieval Diversity",
        symptom=(
            "Top-4 retrieved chunks are four nearly identical paragraphs from INC-1001's summary, "
            "pushing the remediation runbook RB-2001 out of the context window."
        ),
        options=(
            "Apply Maximal Marginal Relevance (MMR) to penalize redundancy among selected chunks",
            "Increase max_retries to 10",
            "Use JWT signatures on AgentCards",
            "Remove negative constraints from the system prompt",
        ),
        correct_index=0,
        explanation=(
            "MMR balances query relevance against similarity to already-selected chunks, "
            "surfacing distinct supporting documents."
        ),
        reference_file="learn/naiverag/practical/06-retrieval-lab.md",
    ),
    DiagnosticScenario(
        id="D5-HALLUCINATION",
        domain="Grounding & Evals",
        symptom=(
            "RAGAS Faithfulness drops to 0.35 because the model answers out-of-context questions "
            "using pretraining memory instead of retrieved postmortems."
        ),
        options=(
            "Add strict negative constraints + temperature=0 + relevance abstention gate",
            "Increase chunk_size to 8000 characters",
            "Use ReWOO parallel tool execution",
            "Disable RBAC access_groups filtering",
        ),
        correct_index=0,
        explanation=(
            "Grounding failures require an abstention gate before generation, deterministic decoding "
            "(temperature=0), and an explicit 'Not found in provided context' rule."
        ),
        reference_file="learn/02_prompts.py",
    ),
    DiagnosticScenario(
        id="D6-CONTEXT-OVERFLOW",
        domain="Token Budget",
        symptom=(
            "Long multi-turn SRE chats exceed the model's context limit and fail with 400 errors "
            "while cost per session spikes 5x."
        ),
        options=(
            "Enforce sliding-window history trimming / summarization + per-call TokenBudget",
            "Add more few-shot examples to every turn",
            "Duplicate ReadinessProbe DB checks",
            "Switch from async to blocking HTTP",
        ),
        correct_index=0,
        explanation=(
            "Pre-flight token counting with sliding-window history trimming and hard TokenBudget caps "
            "prevents context overflow and runaway spend."
        ),
        reference_file="learn/18_token_budget.py",
    ),
    DiagnosticScenario(
        id="D7-SEQUENTIAL-LATENCY",
        domain="Agent Architecture",
        symptom=(
            "An agent runs 3 independent read-only lookups (metrics, runbook, recent deploys) "
            "sequentially via ReACT, tripling P95 latency."
        ),
        options=(
            "Switch independent tool calls to ReWOO / parallel fan-out (LangGraph Send)",
            "Increase prompt injection regex strictness",
            "Lower embedding dimensions from 1024 to 64",
            "Remove circuit breakers",
        ),
        correct_index=0,
        explanation=(
            "When tool inputs don't depend on prior tool outputs, parallel planning/execution "
            "(ReWOO or LangGraph Send fan-out) cuts total latency to the slowest single call."
        ),
        reference_file="learn/14_react_rewoo.py",
    ),
    DiagnosticScenario(
        id="D8-TOOL-INJECTION",
        domain="Security",
        symptom=(
            "A user prompt tricks an agent tool into executing arbitrary Python via eval() "
            "and leaking cross-tenant documents."
        ),
        options=(
            "Remove eval(), validate tool inputs/schemas, sanitize prompt input, and enforce RBAC ACLs",
            "Increase RRF k from 60 to 120",
            "Use larger batch sizes during ingestion",
            "Cache all LLM responses globally across tenants",
        ),
        correct_index=0,
        explanation=(
            "Never execute raw eval() on tool args; combine input validation, safe parsers, "
            "schema-checked tool names, and per-tenant access_groups filtering."
        ),
        reference_file="learn/17_security.py",
    ),
)


def run_interactive(seed: int | None = None) -> None:
    items = list(SCENARIOS)
    rng = random.Random(seed)
    rng.shuffle(items)

    score = 0
    print("=" * 70)
    print("INTERLEAVED DIAGNOSTIC DRILL (8 mixed scenarios)")
    print("=" * 70)
    for idx, sc in enumerate(items, 1):
        print(f"\n[{idx}/{len(items)}] ({sc.domain}) {sc.id}")
        print(f"Symptom: {sc.symptom}\n")
        for opt_i, opt in enumerate(sc.options, 1):
            print(f"  {opt_i}. {opt}")
        raw = input("\nChoose 1-4 (or 'q' to quit): ").strip().lower()
        if raw == "q":
            break
        try:
            choice = int(raw) - 1
        except ValueError:
            choice = -1
        if choice == sc.correct_index:
            score += 1
            print("  [CORRECT]")
        else:
            print(f"  [INCORRECT] Best answer: {sc.correct_index + 1}. {sc.options[sc.correct_index]}")
        print(f"  Why: {sc.explanation}")
        print(f"  Ref: {sc.reference_file}")

    print(f"\nScore: {score}/{len(items)}")


def list_scenarios() -> None:
    print(f"Total interleaved diagnostic scenarios: {len(SCENARIOS)}\n")
    for sc in SCENARIOS:
        print(f"- {sc.id} [{sc.domain}]: {sc.symptom}")
        print(f"  Fix: {sc.options[sc.correct_index]} ({sc.reference_file})")


if __name__ == "__main__":
    if "--list" in sys.argv:
        list_scenarios()
    else:
        run_interactive()
