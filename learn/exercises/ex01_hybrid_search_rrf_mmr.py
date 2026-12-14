"""
EXERCISE 01: Hybrid Search — Reciprocal Rank Fusion (RRF) & MMR Diversity
=========================================================================
PRIMM — Predict BEFORE running:
  1. Why does pure semantic search struggle on exact identifiers like "ADR-3002"
     or "SQLTransientConnectionException"?
  2. In RRF: score(d) = sum(1 / (k + rank)), 1-indexed. If doc A is rank 1 in
     BM25 and missing from dense, vs doc B rank 3 in both (k=60), which wins?
  3. Why must MMR track similarity to *already selected* documents rather than
     only relevance to the query?

Run productive-failure demo:
  uv run python learn/exercises/ex01_hybrid_search_rrf_mmr.py

Verify your TODO implementations:
  uv run python learn/exercises/ex01_hybrid_search_rrf_mmr.py --check
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learn._common import print_primm_header


# ---------------------------------------------------------------------------
# PRODUCTIVE FAILURE OPENER: Why single-signal retrieval fails
# ---------------------------------------------------------------------------

SAMPLE_CORPUS = {
    "INC-1001": "Unindexed JPA query caused SQLTransientConnectionException and HikariCP saturation.",
    "INC-1001-dup": "HikariCP pool exhausted on customer-api due to missing composite index.",
    "ADR-3002": "Readiness probes MUST NOT include downstream PostgreSQL health checks.",
    "RB-2001": "Runbook for HikariCP pool exhaustion: terminate slow queries, roll back deployment.",
}


def demo_productive_failure() -> None:
    """Show how keyword-only and dense-only rankings disagree on real SRE queries."""
    print_primm_header(
        "EX01 — Hybrid Search: RRF & MMR (Productive Failure)",
        subgoals=[
            "Subgoal 1: Fuse heterogeneous ranked lists without score calibration (RRF)",
            "Subgoal 2: Reduce near-duplicate chunks in top-K (MMR)",
            "Subgoal 3: Abstain when both dense and lexical signals fall below threshold",
        ],
        predict_questions=[
            "Which doc wins RRF(k=60): rank 1 in one list, or rank 3 in two lists?",
            "What breaks if MMR selects two near-identical INC-1001 chunks instead of RB-2001?",
        ],
    )
    bm25_ranking = ["ADR-3002", "INC-1001", "RB-2001"]
    dense_ranking = ["INC-1001", "INC-1001-dup", "RB-2001"]
    print("Query: 'Why did readiness probe coupling in ADR-3002 worsen HikariCP?'")
    print(f"  Lexical (BM25) top-3 : {bm25_ranking}")
    print(f"  Semantic (Dense) top-3: {dense_ranking}")
    print("  Notice: Dense missed 'ADR-3002' and packed two near-duplicate INC-1001 docs!\n")


# ---------------------------------------------------------------------------
# FADED EXERCISE 1 — Subgoal 1: Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """
    Combine multiple ranked lists of doc_ids using RRF.

    Formula for each list:
      for 1-based rank r (1, 2, ...) of doc_id:
          scores[doc_id] += 1.0 / (k + r)

    Return list of (doc_id, score) sorted descending by score, then doc_id ascending
    for deterministic tie-breaking.
    """
    scores: dict[str, float] = defaultdict(float)
    # TODO (Subgoal 1): accumulate 1.0 / (k + rank) for each ranking and sort descending
    raise NotImplementedError("TODO: implement reciprocal_rank_fusion")


# ---------------------------------------------------------------------------
# FADED EXERCISE 2 — Subgoal 2: Maximal Marginal Relevance (MMR)
# ---------------------------------------------------------------------------

def mmr_select(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    doc_ids: Sequence[str],
    lambda_param: float = 0.7,
    top_k: int = 2,
) -> list[tuple[str, float]]:
    """
    Select top_k diverse & relevant documents using MMR:
      mmr(d) = lambda_param * sim(d, query) - (1 - lambda_param) * max_{s in selected} sim(d, s)

    Note: normalize query_vec and doc_vecs to unit L2 norm first so cosine sim = dot product.
    Return list of (doc_id, mmr_score_at_selection) in selection order.
    """
    if top_k <= 0 or len(doc_ids) == 0:
        return []
    # TODO (Subgoal 2): normalize vectors, iteratively pick max MMR from remaining indices
    raise NotImplementedError("TODO: implement mmr_select")


# ---------------------------------------------------------------------------
# FADED EXERCISE 3 — Subgoal 3: Relevance Abstention Gate
# ---------------------------------------------------------------------------

def should_abstain(
    max_dense_score: float,
    max_bm25_score: float,
    min_dense: float = 0.25,
    min_bm25: float = 5.0,
) -> bool:
    """Return True only when BOTH signals fail to meet their minimum relevance bar."""
    # TODO (Subgoal 3): return True iff both signals are below threshold
    raise NotImplementedError("TODO: implement should_abstain")


# ---------------------------------------------------------------------------
# VERIFICATION HARNESS
# ---------------------------------------------------------------------------

def check() -> None:
    # 1. RRF check
    rrf = reciprocal_rank_fusion(
        [["ADR-3002", "INC-1001", "RB-2001"], ["INC-1001", "INC-1001-dup", "RB-2001"]],
        k=60,
    )
    assert rrf[0][0] == "INC-1001", f"Expected INC-1001 first, got {rrf}"
    expected_inc = 1 / 62 + 1 / 61
    assert abs(rrf[0][1] - expected_inc) < 1e-9

    # 2. MMR check (near-duplicate doc1 & doc2 vs distinct doc3)
    q = np.array([1.0, 0.0])
    vecs = np.array([
        [0.90, 0.435],   # doc0: very relevant (sub-topic +y)
        [0.89, 0.456],   # doc1: near-duplicate of doc0
        [0.85, -0.527],  # doc2: relevant, diverse (sub-topic -y)
    ])
    ids = ["INC-1001", "INC-1001-dup", "ADR-3002"]
    picked = mmr_select(q, vecs, ids, lambda_param=0.5, top_k=2)
    assert [doc_id for doc_id, _ in picked] == ["INC-1001", "ADR-3002"], (
        f"Expected diversity pick ADR-3002 second, got {picked}"
    )

    # 3. Abstention check
    assert should_abstain(0.10, 1.0) is True
    assert should_abstain(0.80, 1.0) is False
    assert should_abstain(0.10, 9.0) is False
    print("[PASS] EX01 all assertions passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        demo_productive_failure()
        print("Next: implement TODOs in this file, then run with --check")
