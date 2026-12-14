"""
EXERCISE 03: Intent Classification & Multi-Hop Knowledge Graph Traversal
========================================================================
PRIMM — Predict BEFORE running:
  1. Why should "What runbooks cover components that caused INC-1001?" take a
     2-hop Knowledge Graph path rather than pure semantic chunk search?
  2. Look at src/incident_intelligence/intent/classifier.py: when does a query
     become "hybrid" instead of "structured" or "natural_language"?

Run demo:
  uv run python learn/exercises/ex03_intent_and_kg_routing.py

Verify your TODO implementations:
  uv run python learn/exercises/ex03_intent_and_kg_routing.py --check
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learn._common import load_raw_documents, print_primm_header


def demo_intro() -> None:
    docs = load_raw_documents()
    print_primm_header(
        "EX03 — Intent Routing & Multi-Hop Knowledge Graph",
        subgoals=[
            "Subgoal 1: Build a triple-based Knowledge Graph from real documents.json",
            "Subgoal 2: Perform 2-hop traversal (Incident -> Component -> Runbook)",
            "Subgoal 3: Route queries via IntentRouter to vector, KG, or hybrid path",
        ],
        predict_questions=[
            "How many entities/triples are extracted from the 24 real SRE documents?",
            "Which runbooks are reachable in 2 hops from INC-1001 via caused_by -> covers?",
        ],
    )
    print(f"Loaded {len(docs)} real documents from src/incident_intelligence/data/raw/documents.json.\n")


# ---------------------------------------------------------------------------
# FADED EXERCISE 1 — Subgoal 2: 2-Hop Knowledge Graph Traversal
# ---------------------------------------------------------------------------

def find_runbooks_for_incident(
    triples: list[tuple[str, str, str]],
    incident_id: str,
) -> list[str]:
    """
    Given triples (subject, predicate, object):
      1. Direct hop: (incident_id, "mitigated_by", rb_id) or (incident_id, "references", rb_id)
         where rb_id starts with "RB-"
      2. 2-hop: (incident_id, "caused_by", component) AND (rb_id, "covers", component)
         (note: normalize predicate comparison to accept both 'caused_by'/'causedBy'
         and 'mitigated_by'/'mitigatedBy')
    Return sorted unique RB-* IDs.
    """
    # TODO (Subgoal 2): combine direct + 2-hop runbook discovery over triples
    raise NotImplementedError("TODO: implement find_runbooks_for_incident")


# ---------------------------------------------------------------------------
# FADED EXERCISE 2 — Subgoal 3: Query Routing Strategy
# ---------------------------------------------------------------------------

def select_retrieval_strategy(query: str) -> str:
    """
    Use incident_intelligence.intent.router.default_router to return one of:
    'kg_traversal', 'vector_search', or 'hybrid'.
    """
    # TODO (Subgoal 3): delegate to default_router.route(query).retrieval_method
    raise NotImplementedError("TODO: implement select_retrieval_strategy")


# ---------------------------------------------------------------------------
# VERIFICATION HARNESS
# ---------------------------------------------------------------------------

def check() -> None:
    kg_mod = importlib.import_module("learn.ontology.02_build_knowledge_graph")
    kg = kg_mod.build_knowledge_graph_from_dataset()
    assert len(kg.entities) >= 30, "Expected full 24-document KG"

    rbs = find_runbooks_for_incident(kg.triples, "INC-1001")
    assert "RB-2001" in rbs, f"Expected RB-2001 for INC-1001, got {rbs}"
    assert rbs == sorted(set(rbs))

    assert select_retrieval_strategy("Find incidents caused by HikariCP") == "kg_traversal"
    assert select_retrieval_strategy("What caused the customer API latency spike?") == "vector_search"
    assert select_retrieval_strategy("Show me runbooks for INC-1001") == "hybrid"
    print("[PASS] EX03 all assertions passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        demo_intro()
        print("Next: implement TODOs in this file, then run with --check")
