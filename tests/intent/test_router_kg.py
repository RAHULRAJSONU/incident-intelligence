"""Tests for src.incident_intelligence.ontology and IntentRouter KG execution."""

from __future__ import annotations

from incident_intelligence.intent.router import IntentRouter
from incident_intelligence.ontology import KnowledgeGraph


def test_knowledge_graph_loads_corpus_and_traverses() -> None:
    kg = KnowledgeGraph.from_default_dataset()
    assert len(kg.documents) == 24
    assert "INC-1001" in kg.find_incidents_by_component("HikariCP")
    assert "INC-1001" in kg.find_incidents_by_service("customer-api")

    runbooks = kg.find_runbooks_for_entity("HikariCP")
    assert "RB-2001" in runbooks

    related = kg.find_related_incidents("INC-1001")
    assert len(related) >= 1


def test_intent_router_executes_kg_and_hybrid_routes() -> None:
    kg = KnowledgeGraph.from_default_dataset()
    router = IntentRouter(knowledge_graph=kg)

    kg_out = router.execute_route("Find incidents caused by HikariCP", top_k=5)
    assert kg_out["retrieval_method"] == "kg_traversal"
    assert any(r["id"] == "INC-1001" for r in kg_out["results"])

    vec_calls: list[str] = []

    def fake_vector(q: str, k: int) -> list[dict]:
        vec_calls.append(q)
        return [{"id": "VEC-1", "title": "Semantic hit", "score": 0.77, "source": "vector"}]

    hybrid_out = router.execute_route(
        "Show me runbooks for INC-1001", vector_fn=fake_vector, top_k=5
    )
    assert hybrid_out["retrieval_method"] == "hybrid"
    assert len(vec_calls) == 1
    hit_ids = {r["id"] for r in hybrid_out["results"]}
    assert "RB-2001" in hit_ids
    assert "VEC-1" in hit_ids

    nl_out = router.execute_route(
        "What caused the customer API latency spike?", vector_fn=fake_vector, top_k=3
    )
    assert nl_out["retrieval_method"] == "vector_search"
    assert nl_out["results"][0]["id"] == "VEC-1"
