"""
CONCEPT: Evals — Measuring RAG Quality
========================================
Demonstrates four evaluation metrics without requiring RAGAS:

1. Faithfulness    — does every sentence in the answer have support in the context?
2. Answer Relevance — does the answer address the question?
3. Context Precision — are retrieved chunks relevant?
4. Context Recall   — did we retrieve all needed information?

Uses an LLM-as-judge approach (each metric is a prompt to the LLM).
LangSmith can store these results for trending over time.

Run: uv run python learn/15_evals.py
Requires: GROQ_API_KEY in .env
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# EVAL DATASET — (question, ground_truth_answer, retrieved_contexts)
# ---------------------------------------------------------------------------

@dataclass
class EvalSample:
    question: str
    ground_truth: str
    contexts: list[str]
    generated_answer: str = ""


EVAL_DATASET = [
    EvalSample(
        question="What was the root cause of INC-1001?",
        ground_truth="An unindexed JPA query on customer_sessions (18.4 million rows) in release v4.18.2 exhausted HikariCP connection pools.",
        contexts=[
            "Release v4.18.2 introduced a JPA query filtering on (tenant_uuid, session_state) without a corresponding composite B-tree index on aurora-pg-prod-core.",
            "Slow query execution held database connections open far longer than normal, leading to complete connection pool saturation.",
        ],
    ),
    EvalSample(
        question="How long did the INC-1001 outage last?",
        ground_truth="46 minutes, from 14:18 UTC to 15:04 UTC on September 12, 2026.",
        contexts=[
            "On September 12, 2026, between 14:18 UTC and 15:04 UTC, the customer-api service experienced a severe latency spike.",
        ],
    ),
    EvalSample(
        question="What is the capital of France?",   # out-of-domain: should not be in context
        ground_truth="Paris.",
        contexts=[
            "INC-1001: HikariCP connection pool exhausted. Root cause: unindexed query.",
        ],
    ),
]

# ---------------------------------------------------------------------------
# LLM-AS-JUDGE PROMPTS
# ---------------------------------------------------------------------------

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an evaluation judge. Given a context and an answer, \
determine if every factual claim in the answer is supported by the context.

Respond with JSON:
{{"score": 0.0–1.0, "reason": "one sentence explanation"}}

Score 1.0 = fully supported. Score 0.0 = contains unsupported claims.""",
        ),
        (
            "human",
            "Context:\n{context}\n\nAnswer:\n{answer}",
        ),
    ]
)

RELEVANCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an evaluation judge. Given a question and an answer, \
determine if the answer actually addresses the question.

Respond with JSON:
{{"score": 0.0–1.0, "reason": "one sentence explanation"}}

Score 1.0 = directly answers the question.""",
        ),
        ("human", "Question:\n{question}\n\nAnswer:\n{answer}"),
    ]
)

CONTEXT_PRECISION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an evaluation judge. Given a question and retrieved contexts, \
determine what fraction of the contexts are relevant to answering the question.

Respond with JSON:
{{"score": 0.0–1.0, "reason": "one sentence explanation"}}

Score = relevant_chunks / total_chunks.""",
        ),
        (
            "human",
            "Question:\n{question}\n\nContexts:\n{contexts}",
        ),
    ]
)


@dataclass
class EvalResult:
    question: str
    faithfulness: float
    answer_relevance: float
    context_precision: float
    faithfulness_reason: str = ""
    relevance_reason: str = ""
    precision_reason: str = ""


def parse_score(response: str) -> tuple[float, str]:
    """Extract score and reason from JSON LLM response."""
    try:
        data = json.loads(response.strip())
        return float(data.get("score", 0.0)), data.get("reason", "")
    except (json.JSONDecodeError, ValueError):
        return 0.5, "Could not parse judge response"


# ---------------------------------------------------------------------------
# RAG CHAIN (uses context directly — no DB needed for eval demo)
# ---------------------------------------------------------------------------

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using ONLY the provided context. "
            "If the context does not contain the answer, say 'Not found in context.'",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def generate_answer(llm, question: str, contexts: list[str]) -> str:
    context = "\n\n".join(contexts)
    chain = GENERATE_PROMPT | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


# ---------------------------------------------------------------------------
# EVALUATION RUNNER
# ---------------------------------------------------------------------------

def evaluate_sample(llm, sample: EvalSample) -> EvalResult:
    # Generate answer
    sample.generated_answer = generate_answer(llm, sample.question, sample.contexts)

    judge_chain = StrOutputParser()

    # Faithfulness
    faith_response = (FAITHFULNESS_PROMPT | llm | judge_chain).invoke(
        {
            "context": "\n\n".join(sample.contexts),
            "answer": sample.generated_answer,
        }
    )
    faith_score, faith_reason = parse_score(faith_response)

    # Relevance
    rel_response = (RELEVANCE_PROMPT | llm | judge_chain).invoke(
        {"question": sample.question, "answer": sample.generated_answer}
    )
    rel_score, rel_reason = parse_score(rel_response)

    # Context Precision
    prec_response = (CONTEXT_PRECISION_PROMPT | llm | judge_chain).invoke(
        {
            "question": sample.question,
            "contexts": "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(sample.contexts)),
        }
    )
    prec_score, prec_reason = parse_score(prec_response)

    return EvalResult(
        question=sample.question,
        faithfulness=faith_score,
        answer_relevance=rel_score,
        context_precision=prec_score,
        faithfulness_reason=faith_reason,
        relevance_reason=rel_reason,
        precision_reason=prec_reason,
    )


def print_report(results: list[EvalResult]) -> None:
    print(f"\n{'='*70}")
    print("EVALUATION REPORT")
    print(f"{'='*70}")
    for r in results:
        print(f"\nQuestion: {r.question[:60]}...")
        print(f"  Faithfulness    : {r.faithfulness:.2f}  — {r.faithfulness_reason}")
        print(f"  Answer Relevance: {r.answer_relevance:.2f}  — {r.relevance_reason}")
        print(f"  Context Precision: {r.context_precision:.2f}  — {r.precision_reason}")

    avg_faith = sum(r.faithfulness for r in results) / len(results)
    avg_rel   = sum(r.answer_relevance for r in results) / len(results)
    avg_prec  = sum(r.context_precision for r in results) / len(results)
    print(f"\n{'─'*70}")
    print(f"AVERAGES  Faithfulness={avg_faith:.2f}  Relevance={avg_rel:.2f}  Precision={avg_prec:.2f}")

    # Flag the out-of-domain question
    ooc = [r for r in results if r.context_precision < 0.3]
    if ooc:
        print(f"\n⚠ Low context precision detected ({len(ooc)} sample(s)) — retrieval may be off-topic.")


if __name__ == "__main__":
    print_primm_header(
        title="15 — RAG Quality Evals (Faithfulness, Relevance, Precision)",
        subgoals=[
            "Generate grounded answers per EvalSample",
            "Score Faithfulness, Answer Relevance, and Context Precision via JSON judge",
            "Flag low-precision samples caused by off-topic retrieval",
        ],
        predict_questions=[
            "Why should sample 3 ('capital of France') trigger a low Context Precision alert?",
            "Why can an answer be Faithful yet have low Answer Relevance?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic judge scores]\n")
    llm = get_chat_model()
    results = [evaluate_sample(llm, sample) for sample in EVAL_DATASET]
    print_report(results)
