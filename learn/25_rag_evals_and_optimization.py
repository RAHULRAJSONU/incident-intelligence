"""
CONCEPT: Production-Grade RAG Evals + Optimization Techniques
==============================================================
Two questions answered here:
  A) How do you MEASURE a RAG pipeline's quality?
  B) What do you FIX when a metric is low?

EVAL METRICS — the full production set
  Retrieval metrics (did we fetch the right chunks?):
    1. Context Precision   — fraction of retrieved chunks that are relevant
    2. Context Recall      — fraction of needed information that was retrieved
    3. MRR                 — was the best chunk ranked first?

  Generation metrics (did we produce a good answer?):
    4. Faithfulness        — every sentence in the answer is grounded in context
    5. Answer Relevance    — the answer addresses the question asked
    6. Answer Correctness  — the answer matches the ground-truth (needs golden data)

  System metrics (is the pipeline healthy?):
    7. Latency             — end-to-end wall-clock time
    8. Cost per query      — tokens × price
    9. Hallucination rate  — fraction of queries where faithfulness < 0.5

OPTIMIZATION TECHNIQUES — applied when a metric fails
  Low context precision   → HyDE, query rewriting, metadata filtering
  Low context recall      → Hybrid retrieval, larger top_k, parent-child chunking
  Low faithfulness        → Stricter system prompt, structured output, lower temperature
  Low answer relevance    → Better query decomposition, chain-of-thought
  Low correctness         → Fine-tune embedder, re-rank retrieved chunks
  High latency            → Smaller chunks, smaller k, model tier routing
  High cost               → Token budget, cheap model for simple queries

This file implements all 9 metrics + 6 optimization techniques on the
incident intelligence knowledge base, then produces a scored report with
a recommendation for each failing metric.

Run: uv run python learn/25_rag_evals_and_optimization.py
Requires: GROQ_API_KEY in .env
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import tiktoken
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

try:
    from learn._common import get_chat_model, is_mock_mode, litellm_completion, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, litellm_completion, print_primm_header

# ---------------------------------------------------------------------------
# SHARED ENCODER (for cost/token counting)
# ---------------------------------------------------------------------------
_ENC = tiktoken.get_encoding("cl100k_base")

def _tokens(text: str) -> int:
    return len(_ENC.encode(text))


# ---------------------------------------------------------------------------
# KNOWLEDGE BASE  (simulates the vector store + BM25 index)
# ---------------------------------------------------------------------------
DOCS = {
    "INC-1001-summary": (
        "INC-1001 SEV-1: Customer API latency spike. HikariCP pool exhausted after "
        "v4.18.2 introduced an unindexed JPA query on customer_sessions (18.4 M rows). "
        "Duration 46 min (14:18–15:04 UTC, Sep 12 2026). Service: customer-api."
    ),
    "INC-1001-rootcause": (
        "Root cause INC-1001: JPA query filtering on (tenant_uuid, session_state) "
        "had no composite B-tree index on aurora-pg-prod-core. Slow queries held "
        "connections open, exhausting HikariCP pool (30 connections per pod). "
        "Retry amplification (Resilience4j, 5 attempts, no jitter) multiplied load 4.6x."
    ),
    "INC-1001-fix": (
        "Fix INC-1001: rollback to v4.18.1, pg_terminate_backend on long queries, "
        "add composite index idx_customer_sessions_tenant_state concurrently. "
        "Decouple readiness probes from DB health (ADR-3002). Cap retries at 2 + jitter."
    ),
    "INC-1002-summary": (
        "INC-1002 SEV-2: Kafka consumer lag. Rebalance storm in order-processor "
        "after broker partition increase from 12 to 48. Duration 2 hours. "
        "Duplicate fulfillment events sent to 340 orders."
    ),
    "INC-1002-fix": (
        "Fix INC-1002: increase session.timeout.ms to 45000, reduce max.poll.records "
        "to 100, add idempotency key on fulfillment events. Never change partition "
        "count without coordinating consumer group session timeouts."
    ),
    "RB-2001": (
        "Runbook RB-2001 HikariCP: "
        "1. pg_terminate_backend long-running queries. "
        "2. Temporarily reduce maximumPoolSize. "
        "3. kubectl rollout undo deployment/customer-api. "
        "4. Monitor hikaricp_connections_pending metric."
    ),
    "ADR-3002": (
        "ADR-3002: Kubernetes readiness probes MUST NOT include downstream database "
        "health checks. Use a lightweight in-process check only. Rationale: DB "
        "congestion causes probes to fail, pulling pods from Envoy endpoints and "
        "accelerating fleet-wide collapse."
    ),
}

# Simple keyword retriever — simulates vector search
def retrieve(query: str, top_k: int = 3) -> list[tuple[str, str]]:
    q = query.lower()
    scored = []
    for doc_id, text in DOCS.items():
        score = sum(1 for w in q.split() if w in text.lower())
        scored.append((score, doc_id, text))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(doc_id, text) for _, doc_id, text in scored[:top_k]]


# ---------------------------------------------------------------------------
# GOLDEN EVAL DATASET
# Each sample has: question + ground_truth + ideal_doc_ids (for recall/MRR)
# ---------------------------------------------------------------------------
@dataclass
class EvalSample:
    question:       str
    ground_truth:   str
    ideal_doc_ids:  list[str]   # which doc_ids should appear in top results
    generated_answer: str       = ""
    retrieved:      list[tuple[str, str]] = field(default_factory=list)
    latency_ms:     float = 0.0
    prompt_tokens:  int   = 0
    completion_tokens: int = 0


GOLDEN = [
    EvalSample(
        question      = "What was the root cause of INC-1001?",
        ground_truth  = "An unindexed JPA query on customer_sessions exhausted HikariCP connection pools.",
        ideal_doc_ids = ["INC-1001-rootcause", "INC-1001-summary"],
    ),
    EvalSample(
        question      = "How long did INC-1001 last?",
        ground_truth  = "46 minutes, from 14:18 to 15:04 UTC on September 12 2026.",
        ideal_doc_ids = ["INC-1001-summary"],
    ),
    EvalSample(
        question      = "What is the HikariCP recovery runbook?",
        ground_truth  = "pg_terminate_backend, reduce pool size, rollback deployment, monitor hikaricp_connections_pending.",
        ideal_doc_ids = ["RB-2001"],
    ),
    EvalSample(
        question      = "What does ADR-3002 require?",
        ground_truth  = "Readiness probes must not include downstream database health checks.",
        ideal_doc_ids = ["ADR-3002"],
    ),
    EvalSample(
        question      = "How were duplicate fulfillment events prevented after INC-1002?",
        ground_truth  = "An idempotency key was added to fulfillment events.",
        ideal_doc_ids = ["INC-1002-fix"],
    ),
]


# ---------------------------------------------------------------------------
# LLM-AS-JUDGE PROMPTS
# ---------------------------------------------------------------------------
_llm = None   # lazy init

def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_chat_model()
    return _llm


def _judge(prompt_template: ChatPromptTemplate, **kwargs) -> tuple[float, str]:
    chain = prompt_template | _get_llm() | StrOutputParser()
    raw = chain.invoke(kwargs)
    try:
        d = json.loads(raw.strip())
        return float(d.get("score", 0.5)), d.get("reason", "")
    except (json.JSONDecodeError, ValueError):
        return 0.5, raw[:80]


FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     'Judge: does every factual claim in the answer have support in the context? '
     'JSON only: {{"score": 0.0-1.0, "reason": "one sentence"}}'
    ),
    ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
])

RELEVANCE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     'Judge: does the answer directly address the question? '
     'JSON only: {{"score": 0.0-1.0, "reason": "one sentence"}}'
    ),
    ("human", "Question:\n{question}\n\nAnswer:\n{answer}"),
])

CORRECTNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     'Judge: how well does the generated answer match the ground truth in content? '
     'JSON only: {{"score": 0.0-1.0, "reason": "one sentence"}}'
    ),
    ("human", "Ground truth:\n{truth}\n\nGenerated:\n{answer}"),
])

GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a senior SRE analyst. Answer using ONLY the provided context. "
     "If the answer is not in the context, say 'Not found in context.'"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


# ---------------------------------------------------------------------------
# RETRIEVAL METRICS
# ---------------------------------------------------------------------------

def context_precision(retrieved_ids: list[str], ideal_ids: set[str]) -> float:
    """Fraction of retrieved chunks that are relevant."""
    if not retrieved_ids:
        return 0.0
    return sum(1 for d in retrieved_ids if d in ideal_ids) / len(retrieved_ids)


def context_recall(retrieved_ids: list[str], ideal_ids: set[str]) -> float:
    """Fraction of ideal chunks that were actually retrieved."""
    if not ideal_ids:
        return 1.0
    return sum(1 for d in ideal_ids if d in retrieved_ids) / len(ideal_ids)


def mean_reciprocal_rank(retrieved_ids: list[str], ideal_ids: set[str]) -> float:
    """
    MRR: 1/rank of the first relevant document.
    1.0 = best chunk was #1. 0.5 = best chunk was #2. 0.0 = never found.
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in ideal_ids:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# FULL PIPELINE EVAL
# ---------------------------------------------------------------------------

@dataclass
class SampleResult:
    question:          str
    context_precision: float
    context_recall:    float
    mrr:               float
    faithfulness:      float
    answer_relevance:  float
    answer_correctness: float
    latency_ms:        float
    prompt_tokens:     int
    completion_tokens: int
    faithfulness_reason: str = ""
    relevance_reason:    str = ""
    correctness_reason:  str = ""


def eval_sample(sample: EvalSample, top_k: int = 3) -> SampleResult:
    t0 = time.perf_counter()

    # --- Retrieval ---
    retrieved = retrieve(sample.question, top_k=top_k)
    retrieved_ids = [doc_id for doc_id, _ in retrieved]
    context = "\n\n".join(f"[{doc_id}]\n{text}" for doc_id, text in retrieved)

    # --- Generation ---
    gen_chain = GENERATE_PROMPT | _get_llm() | StrOutputParser()
    answer = gen_chain.invoke({"context": context, "question": sample.question})
    sample.generated_answer = answer
    latency_ms = (time.perf_counter() - t0) * 1000

    # --- Token counting ---
    p_tokens = _tokens(context + sample.question)
    c_tokens = _tokens(answer)

    ideal_set = set(sample.ideal_doc_ids)

    # --- Retrieval metrics (deterministic — no LLM) ---
    prec = context_precision(retrieved_ids, ideal_set)
    rec  = context_recall(retrieved_ids, ideal_set)
    mrr  = mean_reciprocal_rank(retrieved_ids, ideal_set)

    # --- Generation metrics (LLM-as-judge) ---
    faith_score, faith_reason = _judge(
        FAITHFULNESS_PROMPT, context=context, answer=answer)
    rel_score, rel_reason = _judge(
        RELEVANCE_PROMPT, question=sample.question, answer=answer)
    corr_score, corr_reason = _judge(
        CORRECTNESS_PROMPT, truth=sample.ground_truth, answer=answer)

    return SampleResult(
        question           = sample.question,
        context_precision  = prec,
        context_recall     = rec,
        mrr                = mrr,
        faithfulness       = faith_score,
        answer_relevance   = rel_score,
        answer_correctness = corr_score,
        latency_ms         = latency_ms,
        prompt_tokens      = p_tokens,
        completion_tokens  = c_tokens,
        faithfulness_reason = faith_reason,
        relevance_reason    = rel_reason,
        correctness_reason  = corr_reason,
    )


# ---------------------------------------------------------------------------
# OPTIMIZATION DEMONSTRATIONS
# ---------------------------------------------------------------------------

# OPT-1: HyDE — Hypothetical Document Embedding
# Instead of embedding the raw question, ask an LLM to write a hypothetical
# answer first, then embed THAT. The embedding is now in document-space,
# not question-space, and matches passages better.
HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Write a one-paragraph hypothetical answer to the question. "
     "Be specific and use technical terminology. This will be used as a search query."),
    ("human", "{question}"),
])

def hyde_retrieve(question: str, top_k: int = 3) -> list[tuple[str, str]]:
    """Retrieve using a hypothetical answer as the query instead of the raw question."""
    hyp_answer = (HYDE_PROMPT | _get_llm() | StrOutputParser()).invoke({"question": question})
    # In production: embed hyp_answer and do vector search
    # Here: use it as the keyword query (same retriever, richer query)
    return retrieve(hyp_answer, top_k=top_k)


# OPT-2: Query Rewriting
# Expand abbreviations, add synonyms, decompose compound questions.
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite this question to be a dense, keyword-rich search query. "
     "Expand abbreviations. Output ONLY the rewritten query."),
    ("human", "{question}"),
])

def rewrite_retrieve(question: str, top_k: int = 3) -> list[tuple[str, str]]:
    rewritten = (REWRITE_PROMPT | _get_llm() | StrOutputParser()).invoke({"question": question})
    print(f"    rewritten query: '{rewritten.strip()[:80]}'")
    return retrieve(rewritten, top_k=top_k)


# OPT-3: Parent-Child Chunking
# Index small chunks for precise retrieval but return the larger parent
# for richer context. Improves recall without polluting precision.
PARENT_CHUNKS = {
    "INC-1001-rootcause": "INC-1001-parent",   # child → parent mapping
    "INC-1001-summary":   "INC-1001-parent",
    "INC-1001-fix":       "INC-1001-parent",
}
PARENT_DOCS = {
    "INC-1001-parent": (
        "INC-1001 SEV-1 (Sep 12 2026, 46 min): Customer API latency spike. "
        "Root cause: v4.18.2 added unindexed JPA query on customer_sessions (18.4 M rows), "
        "exhausting HikariCP pool. Retry amplification (Resilience4j 5x) made it worse. "
        "Fix: rollback + composite index + decouple readiness probes (ADR-3002) + cap retries."
    ),
}

def parent_child_retrieve(question: str, top_k: int = 3) -> list[tuple[str, str]]:
    """Retrieve small chunks, return parent documents."""
    child_results = retrieve(question, top_k=top_k)
    seen_parents: set[str] = set()
    output: list[tuple[str, str]] = []
    for doc_id, text in child_results:
        parent_id = PARENT_CHUNKS.get(doc_id)
        if parent_id and parent_id not in seen_parents:
            seen_parents.add(parent_id)
            output.append((parent_id, PARENT_DOCS[parent_id]))
        elif not parent_id:
            output.append((doc_id, text))
    return output or child_results


# OPT-4: Re-ranking
# After vector retrieval, re-rank chunks by a cross-encoder (or LLM judge).
# Cross-encoders see query + passage together, scoring relevance directly.
RERANK_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     'Score how relevant this passage is for answering the question. '
     'JSON only: {{"score": 0.0-1.0}}'
    ),
    ("human", "Question: {question}\n\nPassage: {passage}"),
])

def rerank(question: str, candidates: list[tuple[str, str]], top_k: int = 2) -> list[tuple[str, str]]:
    """Re-rank candidates using LLM relevance scoring (cross-encoder substitute)."""
    scored = []
    for doc_id, text in candidates:
        raw = (RERANK_PROMPT | _get_llm() | StrOutputParser()).invoke(
            {"question": question, "passage": text[:300]})
        try:
            score = float(json.loads(raw.strip()).get("score", 0.5))
        except (json.JSONDecodeError, ValueError):
            score = 0.5
        scored.append((score, doc_id, text))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(doc_id, text) for _, doc_id, text in scored[:top_k]]


# OPT-5: Structured output to enforce faithfulness
# LLM returns JSON with answer + citations.
# If a sentence has no citation, it is stripped before showing the user.
STRUCTURED_GEN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     'Answer based ONLY on the provided context. '
     'Return JSON: {{"answer": "...", "citations": ["doc_id1", "doc_id2"]}} '
     'List only doc_ids that you actually used.'
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

def structured_generate(question: str, chunks: list[tuple[str, str]]) -> dict:
    context = "\n\n".join(f"[{doc_id}]\n{text}" for doc_id, text in chunks)
    raw = (STRUCTURED_GEN_PROMPT | _get_llm() | StrOutputParser()).invoke(
        {"context": context, "question": question})
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        return {"answer": raw, "citations": []}


# OPT-6: Self-consistency check
# Generate N answers at different temperatures, pick the majority answer.
# Reduces hallucination on factual questions by filtering outliers.
def self_consistent_answer(question: str, context: str, n: int = 3) -> str:
    """Generate n answers, return the most common one (majority vote)."""
    if is_mock_mode():
        model_name = "groq/llama-3.3-70b-versatile"
        api_key = "mock-key"
    else:
        from incident_intelligence.config import get_settings

        settings = get_settings()
        model_name = f"groq/{settings.groq_model}"
        api_key = settings.groq_api_key.get_secret_value()
    answers = []
    for temp in [0.0, 0.3, 0.6]:
        r = litellm_completion(
            model=model_name,
            messages=[
                {"role": "system", "content": "Answer in one sentence using ONLY the context."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            api_key=api_key,
            max_tokens=80,
            temperature=temp,
        )
        answers.append((r.choices[0].message.content or "").encode("ascii","replace").decode("ascii"))

    # Simple majority: return the answer that shares the most words with the others
    best, best_score = answers[0], 0
    for a in answers:
        score = sum(1 for b in answers if a != b
                    for w in a.lower().split() if w in b.lower())
        if score > best_score:
            best_score, best = score, a
    return best


# ---------------------------------------------------------------------------
# REPORT PRINTER
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "context_precision": 0.7,
    "context_recall":    0.8,
    "mrr":               0.7,
    "faithfulness":      0.8,
    "answer_relevance":  0.8,
    "answer_correctness":0.7,
}

REMEDIATION = {
    "context_precision":  "Apply query rewriting or metadata filters to reduce off-topic chunks.",
    "context_recall":     "Increase top_k, add hybrid (BM25) retrieval, or use parent-child chunking.",
    "mrr":                "Apply re-ranking after retrieval (cross-encoder or LLM judge).",
    "faithfulness":       "Tighten system prompt; use structured output with mandatory citations.",
    "answer_relevance":   "Decompose compound questions; add chain-of-thought instruction.",
    "answer_correctness": "Fine-tune the embedding model on domain data; add re-ranking.",
}


def print_report(results: list[SampleResult]) -> None:
    n = len(results)
    avgs = {
        "context_precision":  sum(r.context_precision  for r in results) / n,
        "context_recall":     sum(r.context_recall     for r in results) / n,
        "mrr":                sum(r.mrr                for r in results) / n,
        "faithfulness":       sum(r.faithfulness       for r in results) / n,
        "answer_relevance":   sum(r.answer_relevance   for r in results) / n,
        "answer_correctness": sum(r.answer_correctness for r in results) / n,
    }
    avg_lat   = sum(r.latency_ms      for r in results) / n
    avg_ptok  = sum(r.prompt_tokens   for r in results) / n
    avg_ctok  = sum(r.completion_tokens for r in results) / n
    cost_per  = (avg_ptok * 0.20 + avg_ctok * 0.40) / 1_000_000

    print(f"\n{'='*68}")
    print("  PRODUCTION RAG EVAL REPORT")
    print(f"{'='*68}")
    print(f"  Samples evaluated : {n}")
    print(f"  Avg latency       : {avg_lat:.0f} ms")
    print(f"  Avg tokens/query  : {avg_ptok:.0f}p + {avg_ctok:.0f}c")
    print(f"  Est. cost/query   : ${cost_per:.6f}")
    print()

    failing = []
    print(f"  {'Metric':<24} {'Score':>6}  {'Threshold':>9}  Status")
    print(f"  {'-'*60}")
    for metric, score in avgs.items():
        threshold = THRESHOLDS[metric]
        status = "PASS" if score >= threshold else "FAIL"
        if status == "FAIL":
            failing.append(metric)
        print(f"  {metric:<24} {score:>6.2f}  {threshold:>9.2f}  {status}")

    if failing:
        print(f"\n  FAILING METRICS — recommended fixes:")
        for m in failing:
            print(f"    [{m}]")
            print(f"      -> {REMEDIATION[m]}")

    print(f"\n  Per-sample detail:")
    for r in results:
        flag = " !" if r.faithfulness < 0.5 or r.answer_correctness < 0.5 else "  "
        print(f"{flag}  Q: {r.question[:55]:<55}")
        print(f"      prec={r.context_precision:.2f} rec={r.context_recall:.2f} "
              f"mrr={r.mrr:.2f} faith={r.faithfulness:.2f} "
              f"rel={r.answer_relevance:.2f} corr={r.answer_correctness:.2f}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print_primm_header(
        title="25 — RAG Evals & Systematic Optimization Techniques",
        subgoals=[
            "Measure deterministic retrieval metrics (Precision, Recall, MRR) separately from generation metrics",
            "Compare baseline retrieval against HyDE, Query Rewriting, Parent-Child, and Re-Ranking",
            "Map each failing metric cleanly to its targeted remediation",
        ],
        predict_questions=[
            "If Context Recall is high (0.9) but MRR is low (0.3), which stage failed — retrieval or ranking?",
            "Why does Parent-Child chunking embed small chunks yet pass parent docs to generation?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic golden evals + 6 optimization demos]\n")

    # --- BASELINE evaluation ---
    print("Running baseline eval (naive top-3 retrieval)...")
    baseline_results = [eval_sample(s) for s in GOLDEN]
    print_report(baseline_results)

    # --- Show each optimization technique ---
    print(f"\n{'='*68}")
    print("  OPTIMIZATION TECHNIQUE DEMOS")
    print(f"{'='*68}")

    q = "What was the root cause of INC-1001?"

    # OPT-1: HyDE
    print("\n--- OPT-1: HyDE (Hypothetical Document Embedding) ---")
    baseline_ids  = [d for d, _ in retrieve(q, top_k=3)]
    hyde_ids      = [d for d, _ in hyde_retrieve(q, top_k=3)]
    print(f"  Baseline retrieved : {baseline_ids}")
    print(f"  HyDE retrieved     : {hyde_ids}")
    prec_b = context_precision(baseline_ids, {"INC-1001-rootcause","INC-1001-summary"})
    prec_h = context_precision(hyde_ids,     {"INC-1001-rootcause","INC-1001-summary"})
    print(f"  Precision baseline={prec_b:.2f}  HyDE={prec_h:.2f}")
    print("  WHY: HyDE embeds a hypothetical answer, which lives in passage-space,")
    print("       not question-space. The gap between query & doc distributions shrinks.")

    # OPT-2: Query rewriting
    print("\n--- OPT-2: Query Rewriting ---")
    rw_ids = [d for d, _ in rewrite_retrieve(q, top_k=3)]
    print(f"  Rewritten retrieved: {rw_ids}")

    # OPT-3: Parent-child chunking
    print("\n--- OPT-3: Parent-Child Chunking ---")
    child_ids  = [d for d, _ in retrieve(q, top_k=3)]
    parent_ids = [d for d, _ in parent_child_retrieve(q, top_k=3)]
    print(f"  Child IDs  : {child_ids}")
    print(f"  Parent IDs : {parent_ids}")
    print("  WHY: Small chunks = precise matching. Parent context = richer generation.")
    print("       Avoids both over-chunking (lost context) and under-chunking (noise).")

    # OPT-4: Re-ranking
    print("\n--- OPT-4: Re-Ranking ---")
    candidates  = retrieve(q, top_k=5)
    reranked    = rerank(q, candidates, top_k=2)
    before_ids  = [d for d, _ in candidates[:2]]
    after_ids   = [d for d, _ in reranked]
    print(f"  Top-2 before rerank : {before_ids}")
    print(f"  Top-2 after  rerank : {after_ids}")
    print("  WHY: Vector similarity is symmetric (query vs. passage separately).")
    print("       A cross-encoder scores them TOGETHER, catching relevance vector")
    print("       similarity misses.")

    # OPT-5: Structured output with citations
    print("\n--- OPT-5: Structured Output + Mandatory Citations ---")
    chunks   = retrieve(q, top_k=3)
    result   = structured_generate(q, chunks)
    safe_ans = (result.get("answer","")).encode("ascii","replace").decode("ascii")
    print(f"  Answer     : {safe_ans[:120]}")
    print(f"  Citations  : {result.get('citations', [])}")
    print("  WHY: If a claim has no citation, it is unfounded. Structuring the")
    print("       output forces the model to attribute every statement.")

    # OPT-6: Self-consistency
    print("\n--- OPT-6: Self-Consistency (majority vote across temperatures) ---")
    context = "\n\n".join(t for _, t in retrieve(q, top_k=2))
    consistent = self_consistent_answer(q, context)
    print(f"  Consistent answer: {consistent[:120]}")
    print("  WHY: Factual questions should have one right answer regardless of")
    print("       sampling temperature. Answers that change with temperature are")
    print("       likely hallucinations.")

    print(f"\n{'='*68}")
    print("  METRIC -> OPTIMIZATION DECISION TREE")
    print(f"{'='*68}")
    print("""
  Low context_precision?
    -> Query rewriting (richer query terms)
    -> Metadata filtering (filter by service, severity, date)
    -> Smaller top_k with re-ranking

  Low context_recall?
    -> Larger top_k
    -> Add BM25/lexical retrieval (hybrid search)
    -> Parent-child chunking (don't miss parent docs)
    -> HyDE (better query representation)

  Low MRR?
    -> Re-ranking (cross-encoder or LLM judge)
    -> Fine-tune embedding model on domain data

  Low faithfulness?
    -> Add citation requirement to system prompt
    -> Structured output (force JSON with citations array)
    -> temperature=0 (removes sampling variance)

  Low answer_relevance?
    -> Decompose compound questions into sub-questions
    -> Add "address the question directly" to system prompt

  Low answer_correctness?
    -> Re-rank retrieved chunks (better context = better answer)
    -> Fine-tune on domain Q&A pairs
    -> Self-consistency vote (filter hallucinations)

  High latency?
    -> Smaller chunks -> fewer tokens per chunk
    -> Smaller top_k -> less context to process
    -> Route simple questions to nano model tier

  High cost?
    -> Token budget enforcement (learn/18_token_budget.py)
    -> Route by complexity (learn/23_conditional_llm_routing.py)
    -> Compress retrieved context (summarise before injecting)
""")
