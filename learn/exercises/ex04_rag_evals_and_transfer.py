"""
EXERCISE 04: RAG Evaluation Metrics & Capstone Transfer to src/
==============================================================
PRIMM — Predict BEFORE running:
  1. When can Precision@3 be 1.0 while Recall@3 is 0.5?
  2. Why does MRR reward ranking the first relevant doc at position 1 vs position 3?
  3. How do learn/ prompt rules map into src/incident_intelligence/generation/prompts.py?

Run demo:
  uv run python learn/exercises/ex04_rag_evals_and_transfer.py

Verify your TODO implementations:
  uv run python learn/exercises/ex04_rag_evals_and_transfer.py --check
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Sequence

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learn._common import load_evaluation_queries, print_primm_header


def demo_intro() -> None:
    queries = load_evaluation_queries()
    print_primm_header(
        "EX04 — RAG Evaluation & Transfer to src/",
        subgoals=[
            "Subgoal 1: Compute retrieval quality metrics (Precision@K, Recall@K, MRR, nDCG@K)",
            "Subgoal 2: Aggregate metrics across evaluation_queries.json",
            "Subgoal 3: Transfer prompt & retrieval contracts into src/incident_intelligence/",
        ],
        predict_questions=[
            "If relevant={A, B} and retrieved=[C, A, D], what are Precision@3, Recall@3, and MRR?",
            "Why should golden datasets include query_type tags ('keyword' vs 'semantic')?",
        ],
    )
    print(f"Loaded {len(queries)} golden queries from evaluation_queries.json.\n")


# ---------------------------------------------------------------------------
# FADED EXERCISE 1 — Subgoal 1: Retrieval Evaluation Metrics
# ---------------------------------------------------------------------------

def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 3) -> float:
    """Fraction of top-k retrieved items present in relevant."""
    # TODO (Subgoal 1): handle k <= 0 or empty retrieved, return hits / len(top_k)
    raise NotImplementedError("TODO: implement precision_at_k")


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 3) -> float:
    """Fraction of relevant items captured in top-k retrieved."""
    # TODO (Subgoal 1): handle empty relevant (-> 1.0), return hits / len(set(relevant))
    raise NotImplementedError("TODO: implement recall_at_k")


def mean_reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """1 / rank (1-based) of the first relevant item, or 0.0 if none found."""
    # TODO (Subgoal 1): scan retrieved with enumerate(..., start=1)
    raise NotImplementedError("TODO: implement mean_reciprocal_rank")


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 3) -> float:
    """
    Binary-relevance nDCG@K:
      DCG@K  = sum_{i=1..min(k,len(retrieved))} rel_i / log2(i + 1)
      IDCG@K = sum_{i=1..min(k,len(relevant))}  1.0   / log2(i + 1)
    Return DCG@K / IDCG@K (0.0 if IDCG@K == 0).
    """
    # TODO (Subgoal 1): compute binary DCG@K normalized by ideal IDCG@K
    raise NotImplementedError("TODO: implement ndcg_at_k")


# ---------------------------------------------------------------------------
# FADED EXERCISE 2 — Subgoal 3: Far-Transfer Capstone Check
# ---------------------------------------------------------------------------

def build_strict_sre_system_prompt(max_sentences: int = 4) -> str:
    """
    Build a production SRE system prompt satisfying src/incident_intelligence invariants:
      - Role: Site Reliability Engineer (SRE)
      - Grounding: answer ONLY from provided context
      - Abstention: explicit fallback when info is missing
      - Conciseness: mention the max_sentences limit
    """
    # TODO (Subgoal 3): return strict grounded SRE prompt ready for generation/prompts.py
    raise NotImplementedError("TODO: implement build_strict_sre_system_prompt")


# ---------------------------------------------------------------------------
# VERIFICATION HARNESS
# ---------------------------------------------------------------------------

def check() -> None:
    rel = ["INC-1001", "RB-2001"]
    ret = ["ADR-3002", "INC-1001", "INC-1002"]

    assert abs(precision_at_k(ret, rel, k=3) - 1 / 3) < 1e-9
    assert abs(recall_at_k(ret, rel, k=3) - 0.5) < 1e-9
    assert abs(mean_reciprocal_rank(ret, rel) - 0.5) < 1e-9

    expected_dcg = 1.0 / math.log2(3)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert abs(ndcg_at_k(ret, rel, k=3) - expected_dcg / expected_idcg) < 1e-9

    prompt = build_strict_sre_system_prompt(max_sentences=4).lower()
    assert "only" in prompt and "context" in prompt
    assert "4" in prompt
    assert "sre" in prompt or "site reliability" in prompt
    print("[PASS] EX04 all assertions passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        demo_intro()
        print("Next: implement TODOs in this file, then run with --check")
