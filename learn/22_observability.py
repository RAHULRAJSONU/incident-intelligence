"""
CONCEPT: LangSmith & OpenTelemetry (OTel) for AI Observability
================================================================
Two complementary observability systems:

  LangSmith  — LangChain-native tracing.  Captures every chain/agent run:
               inputs, outputs, intermediate steps, token counts, latency.
               Best for: debugging prompts, eval datasets, LLM-specific metrics.

  OTel       — Vendor-neutral distributed tracing standard (CNCF).
               Captures spans across your whole system: HTTP, DB, LLM calls.
               Best for: production APM, correlating LLM latency with DB latency.

They are complementary, not competing:
  - LangSmith gives you the LLM-specific "inner view" (what did the prompt look like?)
  - OTel gives you the "outer view" (how did the LLM call fit into the HTTP request?)

This file teaches:
  1. LangSmith tracing — configure, run a chain, view the trace
  2. Manual OTel spans — instrument your RAG pipeline with spans
  3. OTel + LangChain callback integration
  4. What to measure (key AI metrics)

Run: uv run python learn/22_observability.py
Requires: GROQ_API_KEY in .env
Optional: LANGCHAIN_API_KEY in .env to send traces to LangSmith cloud
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Any, Generator

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# 1. LANGSMITH TRACING
#
# Enable by setting environment variables — no code change to your chains.
# LangChain reads these automatically.
# ---------------------------------------------------------------------------

import os

def configure_langsmith(project_name: str = "incident-intelligence") -> bool:
    """
    Configure LangSmith tracing.
    Returns True if a real API key is present and live mode is active, False in --mock/dry-run mode.
    """
    os.environ["LANGCHAIN_PROJECT"] = project_name
    api_key = os.environ.get("LANGCHAIN_API_KEY", "")
    if is_mock_mode() or not api_key or api_key == "replace_me":
        # Disable background upload retries cleanly when offline / dry-run.
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        print("  LangSmith configured (dry-run — tracing upload disabled offline)")
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    print(f"  LangSmith active — project: {project_name}")
    return True


# ---------------------------------------------------------------------------
# 2. LANGSMITH MANUAL RUN TAGGING
#
# Tag runs with metadata so you can filter in the LangSmith UI:
# - run_name: human-readable label for the trace
# - tags:     filter by feature, environment, user segment
# - metadata: arbitrary key-value pairs
# ---------------------------------------------------------------------------

def run_chain_with_langsmith_metadata(question: str, context: str) -> str:
    """Run a RAG chain with LangSmith trace metadata attached."""
    from langchain_core.runnables import RunnableConfig

    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer based only on the context provided."),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()

    config = RunnableConfig(
        run_name="rag-answer",          # shows in LangSmith UI trace name
        tags=["rag", "production"],     # filterable tags
        metadata={                      # arbitrary key-value
            "user_id":    "user-42",
            "session_id": str(uuid.uuid4()),
            "environment": "demo",
        },
    )

    return chain.invoke({"context": context, "question": question}, config=config)


# ---------------------------------------------------------------------------
# 3. OPENTELEMETRY SPANS — instrument your RAG pipeline
#
# A "span" is one unit of work with a start time, end time, and attributes.
# Spans nest: the HTTP request span contains the LLM span contains DB spans.
#
# Standard OTel AI semantic conventions (GenAI):
#   gen_ai.system          = "openai" / "anthropic" / "groq"
#   gen_ai.request.model   = "llama-3.3-70b"
#   gen_ai.usage.input_tokens  = 150
#   gen_ai.usage.output_tokens = 42
# ---------------------------------------------------------------------------

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter
from opentelemetry import trace as otel_trace


def setup_otel_console_exporter() -> otel_trace.Tracer:
    """
    Set up OTel to export spans to the console.
    In production: replace ConsoleSpanExporter with OTLPSpanExporter
    pointing at Jaeger, Grafana Tempo, AWS X-Ray, or Datadog.
    """
    provider = TracerProvider()
    provider.add_span_processor(
        SimpleSpanProcessor(ConsoleSpanExporter())
    )
    otel_trace.set_tracer_provider(provider)
    return otel_trace.get_tracer("incident-intelligence")


@contextmanager
def llm_span(
    tracer: otel_trace.Tracer,
    operation: str,
    model: str,
    **extra_attrs: Any,
) -> Generator[Any, None, None]:
    """
    Context manager that wraps an LLM call in an OTel span with
    GenAI semantic convention attributes.
    """
    with tracer.start_as_current_span(f"gen_ai.{operation}") as span:
        span.set_attribute("gen_ai.system",        "groq")
        span.set_attribute("gen_ai.request.model", model)
        for key, value in extra_attrs.items():
            span.set_attribute(key, str(value))
        try:
            yield span
        except Exception as exc:
            span.set_attribute("error.type",    type(exc).__name__)
            span.set_attribute("error.message", str(exc)[:200])
            span.record_exception(exc)
            raise


def instrumented_rag_pipeline(
    tracer: otel_trace.Tracer,
    question: str,
    chunks: list[str],
) -> str:
    """
    Full RAG pipeline with OTel spans on each stage.
    In a real app this would nest inside a parent HTTP request span.
    """
    from incident_intelligence.config import get_settings
    model_name = get_settings().groq_model

    with tracer.start_as_current_span("rag.pipeline") as root_span:
        root_span.set_attribute("rag.question", question[:200])
        root_span.set_attribute("rag.num_chunks", len(chunks))

        # Span 1: retrieval (simulated)
        with tracer.start_as_current_span("rag.retrieve") as retrieve_span:
            time.sleep(0.01)   # simulate DB round-trip
            retrieve_span.set_attribute("rag.retrieve.top_k", len(chunks))
            retrieve_span.set_attribute("rag.retrieve.strategy", "hybrid-rrf")

        # Span 2: LLM call
        context = "\n\n".join(chunks)
        llm = get_chat_model()
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Answer concisely using only the context."),
                ("human", "Context:\n{context}\n\nQuestion: {question}"),
            ]
        )
        chain = prompt | llm | StrOutputParser()

        with llm_span(tracer, "chat", model_name,
                      **{"gen_ai.request.temperature": 0,
                         "gen_ai.request.max_tokens": 150}) as span:
            answer = chain.invoke({"context": context, "question": question})
            # In production: read actual token counts from response.usage
            span.set_attribute("gen_ai.usage.input_tokens",  200)   # estimated
            span.set_attribute("gen_ai.usage.output_tokens", 50)

        root_span.set_attribute("rag.answer_length", len(answer))
        return answer


# ---------------------------------------------------------------------------
# 4. LANGCHAIN CALLBACK HANDLER — capture every LLM call event
#
# Callbacks fire on: chain start/end, LLM start/end, tool start/end, error.
# This is how LangSmith captures traces — it installs a callback handler.
# You can write your own for custom metrics (Prometheus counters, Datadog APM).
# ---------------------------------------------------------------------------

class TokenCostCallback(BaseCallbackHandler):
    """
    Custom callback: accumulate token usage and estimated cost across
    all LLM calls in a chain run.
    """

    # Approximate price per million tokens for the demo model
    INPUT_PRICE_PER_M  = 0.59
    OUTPUT_PRICE_PER_M = 0.79

    def __init__(self) -> None:
        self.total_input_tokens  = 0
        self.total_output_tokens = 0
        self.call_count          = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for gen in generations:
                usage = getattr(gen, "generation_info", {}) or {}
                # LangChain stores usage under different keys depending on provider
                input_t  = (
                    usage.get("prompt_tokens") or
                    usage.get("input_tokens") or
                    usage.get("usage", {}).get("prompt_tokens", 0)
                )
                output_t = (
                    usage.get("completion_tokens") or
                    usage.get("output_tokens") or
                    usage.get("usage", {}).get("completion_tokens", 0)
                )
                self.total_input_tokens  += input_t
                self.total_output_tokens += output_t
                self.call_count          += 1

    @property
    def estimated_cost_usd(self) -> float:
        return (
            self.total_input_tokens  / 1_000_000 * self.INPUT_PRICE_PER_M +
            self.total_output_tokens / 1_000_000 * self.OUTPUT_PRICE_PER_M
        )

    def report(self) -> str:
        return (
            f"LLM calls: {self.call_count} | "
            f"Tokens: {self.total_input_tokens}p + {self.total_output_tokens}c | "
            f"Cost: ${self.estimated_cost_usd:.6f}"
        )


def run_chain_with_cost_callback(question: str, context: str) -> str:
    """Run a chain and capture per-call token costs via a callback."""
    from langchain_core.runnables import RunnableConfig

    cost_cb = TokenCostCallback()
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer concisely using only the context."),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {"context": context, "question": question},
        config=RunnableConfig(callbacks=[cost_cb]),
    )
    print(f"  {cost_cb.report()}")
    return answer


# ---------------------------------------------------------------------------
# WHAT TO MEASURE — Key AI Observability Metrics
# ---------------------------------------------------------------------------

METRICS_TABLE = """
Metric                     | Tool           | Why it matters
---------------------------+----------------+--------------------------------
Token count per request    | LangSmith/OTel | Direct cost driver
Latency (TTFT, total)      | OTel spans     | User experience
Error rate by model        | OTel/LangSmith | Detect provider degradation
Faithfulness score         | LangSmith eval | RAG quality over time
Answer relevance           | LangSmith eval | Retrieval quality
Cost per conversation      | Custom CB      | Budget forecasting
Retrieval latency          | OTel span      | DB / vector store performance
Tool call success rate      | LangSmith      | Agent reliability

TTFT = Time To First Token (streaming latency perceived by user)
"""


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------

CONTEXT = """\
INC-1001: HikariCP pool exhausted after v4.18.2 introduced an unindexed
query on customer_sessions. Outage lasted 46 minutes. Fix: rollback + index.
"""
QUESTION = "How was INC-1001 resolved?"

if __name__ == "__main__":
    print_primm_header(
        title="22 — Observability (LangSmith, OpenTelemetry, Cost Callbacks)",
        subgoals=[
            "Configure LangSmith run metadata tags without changing chain logic",
            "Nest OpenTelemetry GenAI spans around retrieval and generation stages",
            "Track token usage & USD cost via custom LangChain callback handlers",
        ],
        predict_questions=[
            "Why nest OTel spans (`rag.pipeline` -> `rag.retrieve` + `gen_ai.chat`) instead of logging flat timestamps?",
            "When `LANGCHAIN_API_KEY` is missing, why does `configure_langsmith()` return False cleanly?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: tracing dry-run + OTel console spans]\n")
    # --- LangSmith setup ---
    print("=== 1. LangSmith Configuration ===")
    configure_langsmith("incident-intelligence-demo")

    # --- Chain with metadata ---
    print("\n=== 2. Chain Run with LangSmith Metadata ===")
    answer = run_chain_with_langsmith_metadata(QUESTION, CONTEXT)
    safe = answer.strip().encode("ascii", "replace").decode("ascii")
    print(f"  Answer: {safe[:120]}")
    print("  (If LANGCHAIN_API_KEY is set, trace is visible at smith.langchain.com)")

    # --- OTel spans ---
    print("\n=== 3. OpenTelemetry Spans ===")
    tracer = setup_otel_console_exporter()
    answer = instrumented_rag_pipeline(tracer, QUESTION, [CONTEXT])
    safe2 = answer.strip().encode("ascii", "replace").decode("ascii")
    print(f"  Answer: {safe2[:120]}")
    print("  (Span JSON printed above by ConsoleSpanExporter)")

    # --- Cost callback ---
    print("\n=== 4. Token Cost Callback ===")
    answer = run_chain_with_cost_callback(QUESTION, CONTEXT)
    safe = answer.strip().encode("ascii", "replace").decode("ascii")
    print(f"  Answer: {safe[:120]}")

    # --- Metrics table ---
    print("\n=== Key AI Observability Metrics ===")
    print(METRICS_TABLE)

    print("\n=== Interview Summary ===")
    print("""\
  LangSmith = LangChain-native traces. Set LANGCHAIN_TRACING_V2=true.
              Best for: prompt debugging, eval datasets, inner LLM view.

  OTel      = Standard distributed traces (CNCF). Spans nest inside HTTP requests.
              Best for: production APM, correlating LLM + DB + cache latency.

  Together  : LangSmith for the LLM layer, OTel for the infrastructure layer.
              LiteLLM Proxy can emit both simultaneously via success_callback.
""")
