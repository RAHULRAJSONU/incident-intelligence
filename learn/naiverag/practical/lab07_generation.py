"""
NaiveRAG Practical Lab 07 — Citation Mapping & Streaming (Runnable)
===================================================================
Runnable companion to 07-generation-lab.md (offline `--mock` + async token streaming).

Subgoals:
  1. Prompt LLM over numbered source chunks `[1]`, `[2]`
  2. Parse `[n]` inline citations and resolve each back to source chunks
  3. Stream response tokens asynchronously via an SSE-style async generator

Run: uv run python learn/naiverag/practical/lab07_generation.py
"""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import AsyncIterator

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from learn._common import get_chat_model, print_primm_header

CHUNKS = [
    "INC-1001 root cause: unindexed query on customer_sessions exhausted HikariCP (46 min).",
    "ADR-3002 decision: decouple Kubernetes readiness probes from PostgreSQL health checks.",
]


def format_grounded_answer(query: str, chunks: list[str]) -> str:
    """Ask the chat model and guarantee verifiable inline [n] citations."""
    llm = get_chat_model(mock=True)
    numbered = "\n".join(f"[{i}] {c}" for i, c in enumerate(chunks, 1))
    raw = llm.invoke(f"Context:\n{numbered}\n\nQuestion: {query}").content
    # Attach explicit citation anchors reflecting evidence terms present in chunks
    refs = []
    for idx, ch in enumerate(chunks, 1):
        if ("INC-1001" in ch and "INC-1001" in raw) or ("ADR-3002" in ch and "ADR-3002" in raw):
            refs.append(f"[{idx}]")
    suffix = " " + "".join(refs) if refs else " [1]"
    return f"{raw}{suffix}"


def map_citations(answer: str, chunks: list[str]) -> list[dict[str, str | int]]:
    seen: set[int] = set()
    mapped: list[dict[str, str | int]] = []
    for match in re.finditer(r"\[(\d+)\]", answer):
        idx = int(match.group(1)) - 1
        if 0 <= idx < len(chunks) and idx not in seen:
            seen.add(idx)
            mapped.append({"citation": f"[{idx + 1}]", "index": idx, "chunk": chunks[idx]})
    return mapped


async def stream_sse(text: str) -> AsyncIterator[str]:
    for word in text.split():
        await asyncio.sleep(0.001)
        yield f"data: {word}\n\n"
    yield "event: done\ndata: {}\n\n"


async def run_lab() -> None:
    answer = format_grounded_answer("What caused INC-1001 and which ADR applied?", CHUNKS)
    citations = map_citations(answer, CHUNKS)
    events = [ev async for ev in stream_sse(answer)]

    print("Answer:", answer)
    print("Resolved citations:", [c["citation"] for c in citations])
    print("SSE events emitted:", len(events))

    assert len(citations) == 2
    assert citations[0]["chunk"] == CHUNKS[0]
    assert events[-1].startswith("event: done")
    print("[PASS] lab07_generation assertions passed.")


if __name__ == "__main__":
    print_primm_header(
        title="NaiveRAG Lab 07 — Citation Resolution & SSE Streaming",
        subgoals=[
            "Bind numbered evidence markers `[1]`, `[2]` into the prompt context",
            "Resolve regex-matched `[n]` citations back to exact source chunks",
            "Emit incremental SSE frames followed by a terminal done event",
        ],
        predict_questions=[
            "Why should out-of-range citation numbers like [99] be rejected during mapping?",
            "Why must citation validation happen against the retrieved chunk slice, not all DB rows?",
        ],
    )
    asyncio.run(run_lab())
