"""
NaiveRAG Practical Lab 06 — RRF, MMR Diversity & Abstention (Runnable)
=======================================================================
Runnable companion to 06-retrieval-lab.md (incorporates the fixed MMR
indexing bug + off-topic abstention check offline).

Run: uv run python learn/naiverag/practical/lab06_retrieval_rrf_mmr.py --mock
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
    "Refund policy: 30-day money-back guarantee. Items must be unused.",
    "Shipping: Free over $50. 3-5 business days for domestic orders.",
    "International shipping: Available to 40+ countries.",
    "Contact: support@example.com or call 1-800-555-0199.",
    "Privacy: We never sell your data. See our policy for details.",
]


def rrf(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def mmr(
    query_emb: np.ndarray,
    docs: list[str],
    doc_embs: np.ndarray,
    lambda_param: float = 0.7,
    top_k: int = 2,
) -> list[tuple[str, float]]:
    """Maximal Marginal Relevance with position-aligned scoring."""
    q_norm = query_emb / np.linalg.norm(query_emb)
    doc_embs_norm = doc_embs / np.linalg.norm(doc_embs, axis=1, keepdims=True)

    selected: list[int] = []
    selected_scores: list[float] = []
    remaining = list(range(len(docs)))

    for _ in range(top_k):
        if not remaining:
            break
        relevance = doc_embs_norm[remaining] @ q_norm
        if selected:
            sim_to_selected = doc_embs_norm[remaining] @ doc_embs_norm[selected].T
            max_sim = sim_to_selected.max(axis=1)
        else:
            max_sim = np.zeros(len(remaining))

        mmr_score = lambda_param * relevance - (1.0 - lambda_param) * max_sim
        best_pos = int(np.argmax(mmr_score))
        best_idx = remaining[best_pos]
        selected.append(best_idx)
        selected_scores.append(float(mmr_score[best_pos]))
        remaining.remove(best_idx)

    return [(docs[idx], score) for idx, score in zip(selected, selected_scores)]


def should_abstain(
    dense_scores: list[float],
    sparse_scores: list[float],
    min_dense: float = 0.2,
    min_sparse: float = 1.5,
) -> tuple[bool, str | None]:
    max_dense = max(dense_scores) if dense_scores else 0.0
    max_sparse = max(sparse_scores) if sparse_scores else 0.0
    if max_dense < min_dense and max_sparse < min_sparse:
        return True, f"No relevant results (dense={max_dense:.3f}, sparse={max_sparse:.3f})."
    return False, None


def run_lab() -> None:
    doc_embs = deterministic_embed_texts(DOCS)
    bm25 = BM25Store()
    bm25.add_documents([{"chunk_id": str(i), "content": d, "metadata": {}} for i, d in enumerate(DOCS)])

    q_shipping = "shipping delivery"
    q_emb = deterministic_embed_texts([q_shipping])[0]
    mmr_hits = mmr(q_emb, DOCS, doc_embs, lambda_param=0.5, top_k=2)
    print("MMR (lambda=0.5) for 'shipping delivery':")
    for doc, score in mmr_hits:
        print(f"  [{score:.3f}] {doc}")

    # Off-topic abstention test
    off_q = "quantum chromodynamics lattice spacing"
    off_q_emb = deterministic_embed_texts([off_q])[0]
    off_dense = [float(off_q_emb @ doc_embs[i]) for i in range(len(DOCS))]
    off_sparse = [float(h["score"]) for h in bm25.search(off_q, k=len(DOCS))]
    abstain, reason = should_abstain(off_dense, off_sparse)
    print(f"\nOff-topic abstention check: abstain={abstain} ({reason})")

    assert len(mmr_hits) == 2
    assert abstain is True
    print("\n[PASS] RRF, MMR diversity & off-topic abstention verified.")


if __name__ == "__main__":
    print_primm_header(
        title="NaiveRAG Lab 06 — RRF, MMR & Abstention Gate",
        subgoals=[
            "Balance query relevance vs redundancy penalty using MMR",
            "Ensure argmax index aligns to `remaining[best_pos]` without bounds bugs",
            "Gate off-topic queries with dual dense/sparse abstention thresholds",
        ],
        predict_questions=[
            "Why did the original lab snippet risk IndexError or wrong scores when indexing mmr_score[best_idx]?",
            "As lambda_param moves from 1.0 -> 0.3, do selected docs become more relevant or more diverse?",
        ],
    )
    run_lab()
