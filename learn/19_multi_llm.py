"""
CONCEPT: Multi-LLM Model Strategy
====================================
Real production agents use multiple models deliberately:
  - Cheap/fast model  → routing, classification, short answers
  - Expensive/capable → complex reasoning, final synthesis
  - Specialised model → code generation, embeddings, vision

This file teaches:
  1. Model routing — pick the cheapest model that can handle the task
  2. Cascading / fallback — try cheap first, escalate on failure
  3. Task-appropriate model selection table
  4. Using LiteLLM as a unified interface across providers

Run: uv run python learn/19_multi_llm.py
Requires: GROQ_API_KEY in .env
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

import litellm
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

try:
    from learn._common import is_mock_mode, litellm_completion, print_primm_header
except ModuleNotFoundError:
    from _common import is_mock_mode, litellm_completion, print_primm_header

def _runtime_config() -> tuple[str, str]:
    if is_mock_mode():
        return "mock-key", "llama-3.3-70b-versatile"
    from incident_intelligence.config import get_settings

    settings = get_settings()
    return settings.groq_api_key.get_secret_value(), settings.groq_model


API_KEY, GROQ_MODEL = _runtime_config()

# ---------------------------------------------------------------------------
# 1. TASK COMPLEXITY CLASSIFIER
#    Use a tiny/fast model to decide which model the real task needs.
#    This avoids burning expensive tokens on simple questions.
# ---------------------------------------------------------------------------

class TaskComplexity(str, Enum):
    SIMPLE   = "simple"    # factual lookup, yes/no, single-hop
    MODERATE = "moderate"  # multi-step, comparison, summarisation
    COMPLEX  = "complex"   # planning, code generation, multi-document synthesis


# Model tiers — swap these for your actual available models
MODEL_TIERS = {
    TaskComplexity.SIMPLE:   "groq/allam-2-7b",        # fastest, cheapest
    TaskComplexity.MODERATE: "groq/qwen/qwen3.8-27b",  # mid-tier
    TaskComplexity.COMPLEX:  "groq/qwen/qwen3.8-27b",  # best available on this key
}

CLASSIFY_SYSTEM = """\
You are a task complexity classifier. Given a user question, respond with
exactly one word: simple, moderate, or complex.

simple   = factual lookup, yes/no, single-hop ("How long did INC-1001 last?")
moderate = comparison, summarisation, 2-3 step ("Compare INC-1001 and INC-1002")
complex  = planning, code, multi-document synthesis ("Design a runbook for pool exhaustion")
"""

def classify_task(question: str) -> TaskComplexity:
    """Use cheapest model to classify task complexity."""
    if is_mock_mode():
        q = question.lower()
        if any(w in q for w in ("design", "architect", "runbook", "plan")):
            return TaskComplexity.COMPLEX
        if any(w in q for w in ("compare", "summarise", "summarize", "versus")):
            return TaskComplexity.MODERATE
        return TaskComplexity.SIMPLE
    response = litellm_completion(
        model=MODEL_TIERS[TaskComplexity.SIMPLE],
        messages=[
            {"role": "system", "content": CLASSIFY_SYSTEM},
            {"role": "user",   "content": question},
        ],
        api_key=API_KEY,
        max_tokens=5,
        temperature=0,
    )
    label = response.choices[0].message.content.strip().lower()
    try:
        return TaskComplexity(label)
    except ValueError:
        return TaskComplexity.MODERATE  # safe default


def route_and_answer(question: str, context: str = "") -> dict[str, Any]:
    """
    1. Classify complexity (cheap model).
    2. Route to the appropriate model tier.
    3. Answer with the selected model.
    """
    complexity = classify_task(question)
    model = MODEL_TIERS[complexity]

    t0 = time.perf_counter()
    response = litellm_completion(
        model=model,
        messages=[
            {"role": "system", "content": "You are a concise SRE incident analyst. Answer in 1-2 sentences."},
            {"role": "user",   "content": f"Context: {context}\n\nQuestion: {question}" if context else question},
        ],
        api_key=API_KEY,
        max_tokens=200,
        temperature=0,
    )
    elapsed = time.perf_counter() - t0

    return {
        "question": question,
        "complexity": complexity.value,
        "model_used": model,
        "answer": response.choices[0].message.content,
        "tokens": {
            "prompt":     response.usage.prompt_tokens,
            "completion": response.usage.completion_tokens,
        },
        "latency_ms": round(elapsed * 1000),
    }


# ---------------------------------------------------------------------------
# 2. CASCADING FALLBACK — try primary, escalate on failure or low confidence
# ---------------------------------------------------------------------------

def cascading_answer(question: str, context: str = "") -> dict[str, Any]:
    """
    Try the cheap model first. If it says 'I don't know' or hits an error,
    automatically escalate to the more capable model.
    """
    uncertainty_phrases = [
        "i don't know", "i don't have", "i cannot", "not in context",
        "insufficient", "unclear", "i'm not sure",
    ]

    attempts = []
    for complexity in [TaskComplexity.SIMPLE, TaskComplexity.MODERATE, TaskComplexity.COMPLEX]:
        model = MODEL_TIERS[complexity]
        # Avoid duplicate model calls when tiers map to the same model
        if attempts and MODEL_TIERS[complexity] == MODEL_TIERS[list(TaskComplexity)[list(TaskComplexity).index(complexity) - 1]]:
            continue
        try:
            t0 = time.perf_counter()
            response = litellm_completion(
                model=model,
                messages=[
                    {"role": "system", "content":
                        "Answer based only on the provided context. "
                        "If the context does not contain the answer, say 'I don't know'."
                    },
                    {"role": "user", "content":
                        f"Context: {context}\n\nQuestion: {question}" if context else question
                    },
                ],
                api_key=API_KEY,
                max_tokens=300,
                temperature=0,
            )
            elapsed = time.perf_counter() - t0
            answer = response.choices[0].message.content

            attempts.append({
                "model": model,
                "answer": answer,
                "latency_ms": round(elapsed * 1000),
                "tokens": response.usage.total_tokens,
            })

            # If the model expressed uncertainty, escalate
            if any(phrase in answer.lower() for phrase in uncertainty_phrases):
                continue   # try next tier

            return {"final_answer": answer, "attempts": attempts}

        except Exception as exc:
            attempts.append({"model": model, "error": str(exc)[:100]})
            continue  # escalate on API error

    # Return best available even if uncertain
    return {"final_answer": attempts[-1].get("answer", "No answer"), "attempts": attempts}


# ---------------------------------------------------------------------------
# 3. LITELLM UNIFIED INTERFACE — same call syntax for any provider
# ---------------------------------------------------------------------------

def demo_litellm_unified() -> None:
    """
    LiteLLM normalises provider differences so you can swap models
    by changing one string without changing any other code.
    """
    print("=== LiteLLM Unified Interface ===")
    question = "What is a connection pool in one sentence?"

    # All use the exact same litellm.completion() call
    models_to_try = [
        f"groq/{GROQ_MODEL}",            # Groq
        # "openai/gpt-4o-mini",           # OpenAI   (needs OPENAI_API_KEY)
        # "anthropic/claude-3-haiku",     # Anthropic (needs ANTHROPIC_API_KEY)
        # "bedrock/nova-micro",           # AWS Bedrock (needs AWS creds)
    ]

    for model in models_to_try:
        try:
            r = litellm_completion(
                model=model,
                messages=[{"role": "user", "content": question}],
                api_key=API_KEY,
                max_tokens=60,
                temperature=0,
            )
            answer = r.choices[0].message.content.strip().encode("ascii", "replace").decode("ascii")
            print(f"  [{model}] {answer}")
        except Exception as e:
            print(f"  [{model}] ERROR: {str(e)[:60]}")


# ---------------------------------------------------------------------------
# 4. TASK-APPROPRIATE MODEL TABLE (reference, not code)
# ---------------------------------------------------------------------------
#
# Task                      | Recommended tier     | Why
# --------------------------+---------------------+-----------------------------
# Intent classification     | Small (8B)           | Binary/few-class output
# History summarisation     | Small-Mid (8-27B)    | Extractive, no reasoning
# RAG answer generation     | Mid (27-70B)         | Needs reading comprehension
# Code generation           | Code-specialised     | StarCoder, DeepSeek-Coder
# Multi-doc synthesis       | Large (70B+)         | Long context, reasoning
# Embedding                 | Embedding model      | Different architecture
# Reranking                 | CrossEncoder         | Ranking-specific training
#
# Cost rule of thumb: use the smallest model that gets the job done.
# A 70B model costs ~12× more than an 8B model per token.


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print_primm_header(
        title="19 — Multi-LLM Routing & Cascading Fallback",
        subgoals=[
            "Classify incoming query complexity on a cheap/fast model",
            "Route simple vs complex prompts to the matching model tier",
            "Escalate to larger tiers only when cheap tier expresses uncertainty or errors",
        ],
        predict_questions=[
            "Why does cascading_answer skip adjacent tiers that point to the same model string?",
            "Roughly how much cheaper per token is routing simple queries to an 8B tier vs 70B?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic complexity routing & fallback]\n")
    CONTEXT = """\
INC-1001: HikariCP pool exhausted because v4.18.2 added an unindexed query
on customer_sessions. Duration: 46 minutes. Fix: rollback + composite index.
INC-1002: Kafka rebalance storm. Duration: 2 hours. Fix: session timeout tuning.
"""

    # --- Model routing ---
    print("=== Model Routing by Complexity ===")
    questions = [
        "How long did INC-1001 last?",                                      # simple
        "Compare the root causes of INC-1001 and INC-1002.",               # moderate
        "Design a runbook to prevent connection pool exhaustion incidents.", # complex
    ]
    for q in questions:
        result = route_and_answer(q, CONTEXT)
        print(f"\n  Q: {q[:60]}")
        print(f"  Complexity : {result['complexity']}")
        print(f"  Model      : {result['model_used']}")
        print(f"  Tokens     : {result['tokens']['prompt']}p + {result['tokens']['completion']}c")
        print(f"  Latency    : {result['latency_ms']}ms")
        print(f"  Answer     : {result['answer'][:120]}")

    # --- Cascading fallback ---
    print("\n\n=== Cascading Fallback ===")
    result = cascading_answer("What caused INC-1001?", CONTEXT)
    print(f"  Final answer: {result['final_answer'][:120]}")
    print(f"  Attempts made: {len(result['attempts'])}")
    for a in result["attempts"]:
        print(f"    - {a.get('model')}: {a.get('tokens', '?')} tokens")

    # --- Unified interface ---
    print()
    demo_litellm_unified()
