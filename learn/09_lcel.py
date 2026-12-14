"""
CONCEPT: LCEL — LangChain Expression Language
==============================================
Demonstrates the pipe operator |, RunnableParallel, RunnableLambda,
streaming, and async invocation.

Run: uv run python learn/09_lcel.py
Requires: GROQ_API_KEY in .env
"""

import asyncio
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

llm = get_chat_model()

# ---------------------------------------------------------------------------
# 1. BASIC CHAIN — prompt | llm | parser
#    Each | creates a RunnableSequence. It is lazy (nothing runs until .invoke)
# ---------------------------------------------------------------------------

classify_prompt = ChatPromptTemplate.from_template(
    "Classify this incident root cause in one word (database/network/deployment/other):\n{text}"
)
summarise_prompt = ChatPromptTemplate.from_template(
    "Summarise this incident in one sentence:\n{text}"
)

classify_chain = classify_prompt | llm | StrOutputParser()
summarise_chain = summarise_prompt | llm | StrOutputParser()

INCIDENT_TEXT = """\
INC-1001: HikariCP connection pool exhausted because v4.18.2 added an unindexed
JPA query on customer_sessions (18.4 M rows), holding connections open far longer
than expected.
"""


def demo_basic_chain() -> None:
    print("=== 1. Basic chain ===")
    category = classify_chain.invoke({"text": INCIDENT_TEXT})
    print(f"Category: {category}")


# ---------------------------------------------------------------------------
# 2. RUNNABLE PARALLEL — run two chains concurrently, combine results
# ---------------------------------------------------------------------------

parallel_chain = RunnableParallel(
    category=classify_chain,
    summary=summarise_chain,
)


def demo_parallel() -> None:
    print("\n=== 2. RunnableParallel ===")
    result: dict[str, str] = parallel_chain.invoke({"text": INCIDENT_TEXT})
    print(f"Category : {result['category']}")
    print(f"Summary  : {result['summary']}")


# ---------------------------------------------------------------------------
# 3. RUNNABLEPASSTHROUGH — pass input through unchanged alongside chain output
# ---------------------------------------------------------------------------

passthrough_chain = (
    RunnableParallel(
        original=RunnablePassthrough(),   # keeps the original input dict
        category=classify_chain,
    )
)


def demo_passthrough() -> None:
    print("\n=== 3. RunnablePassthrough ===")
    result = passthrough_chain.invoke({"text": INCIDENT_TEXT})
    print(f"Original text length: {len(result['original']['text'])} chars")
    print(f"Category: {result['category']}")


# ---------------------------------------------------------------------------
# 4. RUNNABLELAMBDA — wrap any Python function as a Runnable
# ---------------------------------------------------------------------------

def add_incident_prefix(data: dict[str, Any]) -> dict[str, Any]:
    """Pre-processing step: strip leading whitespace and add INC prefix check."""
    text = data["text"].strip()
    if not text.startswith("INC-"):
        text = "UNKNOWN-ID: " + text
    return {"text": text}


normalise = RunnableLambda(add_incident_prefix)
full_chain = normalise | classify_chain


def demo_lambda() -> None:
    print("\n=== 4. RunnableLambda pre-processing ===")
    result = full_chain.invoke({"text": "  HikariCP pool exhaustion from bad query"})
    print(f"Category (no INC prefix): {result}")


# ---------------------------------------------------------------------------
# 5. STREAMING — iterate tokens as they arrive
# ---------------------------------------------------------------------------

stream_prompt = ChatPromptTemplate.from_template(
    "In 3 bullet points, what are the corrective actions for this incident?\n{text}"
)
stream_chain = stream_prompt | llm | StrOutputParser()


def demo_streaming() -> None:
    print("\n=== 5. Streaming ===")
    print("Tokens: ", end="", flush=True)
    for chunk in stream_chain.stream({"text": INCIDENT_TEXT}):
        print(chunk, end="", flush=True)
    print()


# ---------------------------------------------------------------------------
# 6. ASYNC INVOCATION
# ---------------------------------------------------------------------------

async def demo_async() -> None:
    print("\n=== 6. Async invocation ===")
    result = await classify_chain.ainvoke({"text": INCIDENT_TEXT})
    print(f"Async category: {result}")

    # Batch async — multiple inputs concurrently
    texts = [
        {"text": "Kafka consumer rebalance caused duplicate events"},
        {"text": "Redis cache stampede after TTL expiry"},
    ]
    results = await classify_chain.abatch(texts)
    print("Batch results:", results)


if __name__ == "__main__":
    print_primm_header(
        title="09 — LCEL (LangChain Expression Language)",
        subgoals=[
            "Compose prompt | llm | parser chains with the pipe operator",
            "Fan out concurrent branches via RunnableParallel & RunnablePassthrough",
            "Pre-process inputs with RunnableLambda and run sync / stream / async",
        ],
        predict_questions=[
            "Why does defining classify_chain = classify_prompt | llm | StrOutputParser() make zero network calls?",
            "In demo_lambda(), why does 'UNKNOWN-ID: ' get prepended before classification?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic Runnable pipeline]\n")
    demo_basic_chain()
    demo_parallel()
    demo_passthrough()
    demo_lambda()
    demo_streaming()
    asyncio.run(demo_async())
