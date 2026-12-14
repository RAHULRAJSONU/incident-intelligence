"""
NaiveRAG Practical Lab 05 — Embeddings, BM25 & RRF (Runnable)
==============================================================
Runnable companion to 05-embedding-lab.md that executes offline using
deterministic_embed_texts() + pure-Python BM25 / RRF without model downloads.

Run: uv run python learn/naiverag/practical/lab05_embedding.py --mock
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from learn._common import deterministic_embed_texts, print_primm_header
from incident_intelligence.retrieval.bm25_store import BM25Store

DOCS = [
    "Refund policy: 30-day money-back guarantee on unused items.",
    "Free shipping on domestic orders over $50.",
    "Contact support@example.com for order issues.",
]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def rrf(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def run_lab() -> None:
    doc_matrix = deterministic_embed_texts(DOCS)

    def dense_search(query: str, top_k: int = 2) -> list[tuple[str, float]]:
        q_vec = deterministic_embed_texts([query])[0]
        scored = [(doc, cosine_sim(q_vec, doc_matrix[i])) for i, doc in enumerate(DOCS)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    bm25 = BM25Store()
    bm25.add_documents([{"chunk_id": str(i), "content": d, "metadata": {}} for i, d in enumerate(DOCS)])

    def sparse_search(query: str, top_k: int = 2) -> list[tuple[str, float]]:
        return [(hit["content"], float(hit["score"])) for hit in bm25.search(query, k=top_k)]

    query = "shipping policy"
    dense_hits = dense_search(query, top_k=3)
    sparse_hits = sparse_search(query, top_k=3)
    fused = rrf([dense_hits, sparse_hits])

    print("Dense top-2 :", [(d[:35], round(s, 3)) for d, s in dense_hits[:2]])
    print("Sparse top-2:", [(d[:35], round(s, 3)) for d, s in sparse_hits[:2]])
    print("RRF fused   :", [(d[:35], round(s, 4)) for d, s in fused[:2]])

    assert "shipping" in sparse_hits[0][0].lower()
    assert fused[0][1] > fused[-1][1]
    print("\n[PASS] Dense + BM25 + RRF ranking verified offline.")


if __name__ == "__main__":
    print_primm_header(
        title="NaiveRAG Lab 05 — Embeddings, BM25 & RRF",
        subgoals=[
            "Score cosine similarity over normalized vectors",
            "Retrieve exact keyword matches with BM25Store",
            "Fuse heterogeneous score scales via Reciprocal Rank Fusion",
        ],
        predict_questions=[
            "Why can't we simply add raw cosine score (0.4) to raw BM25 score (8.2)?",
            "Why does RRF ignore raw similarity values and use 1 / (k + rank)?",
        ],
    )
    run_lab()
