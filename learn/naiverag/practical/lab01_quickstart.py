"""
NaiveRAG Practical Lab 01 — Mini RAG Quickstart (Runnable Offline)
==================================================================
Runnable companion to 01-quickstart.md (zero external APIs or models required).

Subgoals:
  1. Chunk sample knowledge text at sentence boundaries with max length
  2. Embed & rank chunks by cosine similarity against a user query
  3. Generate a grounded answer and verify abstention on low relevance

Run: uv run python learn/naiverag/practical/lab01_quickstart.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from learn._common import deterministic_embed_texts, get_chat_model, print_primm_header

SAMPLE_DOC = """\
INC-1001 happened on Sep 12 2026 in customer-api because an unindexed JPA query exhausted HikariCP.
Fix INC-1001 by rolling back to v4.18.1, adding a composite B-tree index, and decoupling readiness probes.
INC-1002 caused duplicate fulfillment events due to a Kafka consumer rebalance storm after partition changes.
"""


def chunk_text(text: str, max_len: int = 120) -> list[str]:
    """Group sentences into bounded chunks preserving sentence boundaries."""
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        candidate = f"{current}. {sent}" if current else sent
        if len(candidate) <= max_len:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def retrieve_top(query: str, chunks: list[str], top_k: int = 2) -> list[tuple[float, str]]:
    vectors = deterministic_embed_texts([query] + chunks, dim=64)
    q_vec, c_vecs = vectors[0], vectors[1:]
    scored = sorted(
        [(cosine_sim(q_vec, vec), text) for vec, text in zip(c_vecs, chunks)],
        key=lambda x: x[0],
        reverse=True,
    )
    return scored[:top_k]


def run_lab() -> None:
    chunks = chunk_text(SAMPLE_DOC, max_len=140)
    hits = retrieve_top("Why did HikariCP fail in INC-1001?", chunks, top_k=2)
    context = "\n".join(text for _, text in hits)

    llm = get_chat_model(mock=True)
    sys_rule = "Answer based ONLY on the provided context. If insufficient, reply 'I don't have that information.'\n"
    answer = llm.invoke(f"{sys_rule}Context:\n{context}\n\nQuestion: Why did INC-1001 fail?").content
    abstain = llm.invoke(f"{sys_rule}Context:\n{context}\n\nQuestion: What is the capital of France?").content

    print(f"Chunks: {len(chunks)} | Top hit score={hits[0][0]:.3f}")
    print(f"Grounded answer: {answer}")
    print(f"Abstention answer: {abstain}")

    assert chunks
    assert "INC-1001" in hits[0][1]
    assert "HikariCP" in answer or "customer_sessions" in answer
    assert "don't have that information" in abstain.lower() or "not found" in abstain.lower()
    print("[PASS] lab01_quickstart assertions passed.")


if __name__ == "__main__":
    print_primm_header(
        title="NaiveRAG Lab 01 — Minimal End-to-End RAG",
        subgoals=[
            "Split raw document text cleanly by sentence budget",
            "Score query-chunk cosine similarity deterministically",
            "Generate grounded answer & abstain on out-of-domain query",
        ],
        predict_questions=[
            "Why must chunks respect max_len rather than arbitrary character slicing?",
            "What happens if similarity gating is skipped on unrelated questions?",
        ],
    )
    run_lab()
