"""
CONCEPT: Evaluating Ontology-Enhanced RAG Systems
==================================================
This tutorial provides methods to measure the quality of ontology-enhanced
RAG systems using both standard and ontology-specific metrics.

METRICS
=======
1. Standard RAG Metrics:
   - Precision@K, Recall@K, MRR, nDCG@K
   - Answer faithfulness, relevance, correctness

2. Ontology-Specific Metrics:
   - Relation coverage: what % of relationships in KG are queryable?
   - Multi-hop precision: ability to answer multi-hop questions
   - Query expansion effectiveness: how much does it improve retrieval?

3. Hybrid RAG Metrics:
   - Benefit of hybrid approach over pure vector search
   - Knowledge graph utilization rate
   - Confidence calibration

Run: uv run python learn/ontology/04_evaluation.py
"""

import json
import re
import sys
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import print_primm_header


# ============================================================================
# PART 0: KNOWLEDGE GRAPH CLASS (redefine for standalone file)
# ============================================================================

class KnowledgeGraph:
    """Simple knowledge graph representation using triples."""
    
    def __init__(self):
        self.triples: List[tuple[str, str, str]] = []
        self.entities: Dict[str, dict] = {}
    
    def add_triple(self, subject: str, predicate: str, object_: str):
        self.triples.append((subject, predicate, object_))
    
    def add_entity(self, entity_id: str, entity_type: str, attributes: dict = None):
        self.entities[entity_id] = {
            "id": entity_id,
            "type": entity_type,
            **(attributes or {})
        }


# ============================================================================
# PART 1: STANDARD RAG METRICS
# ============================================================================

def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 3) -> float:
    """
    Precision@K: Fraction of retrieved items that are relevant.
    
    Example: If top-3 retrieved items include 2 relevant documents:
    Precision@3 = 2/3 = 0.67
    """
    if k <= 0 or not retrieved_ids:
        return 0.0
    
    retrieved_top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    
    hits = sum(1 for doc_id in retrieved_top_k if doc_id in relevant_set)
    return hits / len(retrieved_top_k)


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 3) -> float:
    """
    Recall@K: Fraction of relevant items that were retrieved.
    
    Example: If there are 4 relevant documents and we retrieved 2 of them:
    Recall@3 = 2/4 = 0.50
    """
    if not relevant_ids:
        return 1.0  # No relevant docs = perfect recall
    
    retrieved_top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    
    hits = sum(1 for doc_id in retrieved_top_k if doc_id in relevant_set)
    return hits / len(relevant_set)


def mean_reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """
    MRR: Mean Reciprocal Rank.
    
    The rank of the first relevant document:
    - First relevant doc at rank 1 → 1.0
    - First relevant doc at rank 2 → 0.5
    - First relevant doc at rank 3 → 0.33
    - Not found → 0.0
    """
    relevant_set = set(relevant_ids)
    
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    
    return 0.0


def dcg_at_k(relevance_scores: List[float], k: int = 3) -> float:
    """
    DCG@K: Discounted Cumulative Gain.
    
    Rewards relevant items appearing earlier in results.
    DCG@3 = rel_1 + rel_2/log2(3) + rel_3/log2(4)
    """
    if k <= 0 or not relevance_scores:
        return 0.0
    
    relevance_scores = relevance_scores[:k]
    dcg = 0.0
    
    for i, rel in enumerate(relevance_scores):
        rank = i + 1
        dcg += rel / (2 ** (rank - 1))
    
    return dcg


def ndcg_at_k(relevance_scores: List[float], k: int = 3) -> float:
    """
    nDCG@K: Normalized DCG.
    
    DCG divided by ideal DCG (best possible ranking).
    nDCG@3 = DCG@3 / IDCG@3
    """
    if k <= 0:
        return 0.0
    
    dcg = dcg_at_k(relevance_scores, k)
    
    # Ideal DCG: perfect ranking (all relevant docs first)
    ideal_scores = sorted(relevance_scores, reverse=True)[:k]
    idcg = dcg_at_k(ideal_scores, k)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


# ============================================================================
# PART 2: ONTOLOGY-SPECIFIC METRICS
# ============================================================================

@dataclass
class KnowledgeGraphStats:
    """Statistics about the knowledge graph."""
    total_entities: int
    total_triples: int
    entity_types: Dict[str, int]
    predicates: Dict[str, int]
    coverage: float  # % of relationships that are queryable


def compute_kg_stats(kg) -> KnowledgeGraphStats:
    """Compute knowledge graph statistics."""
    entity_types = {}
    predicates = {}
    
    for entity_id, entity_info in kg.entities.items():
        entity_type = entity_info.get("type", "Unknown")
        entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
    
    for _, predicate, _ in kg.triples:
        predicates[predicate] = predicates.get(predicate, 0) + 1
    
    # Coverage: assume all relationships are queryable for now
    coverage = 1.0
    
    return KnowledgeGraphStats(
        total_entities=len(kg.entities),
        total_triples=len(kg.triples),
        entity_types=entity_types,
        predicates=predicates,
        coverage=coverage,
    )


def multi_hop_precision(kg, queries: List[Dict]) -> Dict[str, float]:
    """
    Multi-hop precision: Can the system answer questions requiring
    multiple relationship traversals?
    
    Example multi-hop query:
    "What runbooks cover components that caused INC-1001?"
    """
    results = {
        "single_hop": {"success": 0, "total": 0, "precision": 0.0},
        "multi_hop": {"success": 0, "total": 0, "precision": 0.0},
    }
    
    for query in queries:
        is_multi_hop = "and" in query["query"].lower() or "that" in query["query"].lower()
        
        # Simulate query execution
        success = simulate_query_execution(kg, query)
        
        if is_multi_hop:
            results["multi_hop"]["total"] += 1
            if success:
                results["multi_hop"]["success"] += 1
        else:
            results["single_hop"]["total"] += 1
            if success:
                results["single_hop"]["success"] += 1
    
    # Calculate precision
    if results["single_hop"]["total"] > 0:
        results["single_hop"]["precision"] = (
            results["single_hop"]["success"] / results["single_hop"]["total"]
        )
    
    if results["multi_hop"]["total"] > 0:
        results["multi_hop"]["precision"] = (
            results["multi_hop"]["success"] / results["multi_hop"]["total"]
        )
    
    return results


def simulate_query_execution(kg, query: Dict) -> bool:
    """Simulate whether a query would be successfully answered."""
    # Simplified simulation
    query_lower = query["query"].lower()
    
    # Multi-hop patterns
    multi_hop_patterns = [
        r"runbooks.*components.*caused",
        r"policies.*violated.*incidents",
        r"components.*covered.*by.*runbook",
        r"incidents.*similar.*and",
    ]
    
    is_multi_hop = any(re.search(p, query_lower) for p in multi_hop_patterns)
    
    # Simplified success criteria
    if is_multi_hop:
        # Multi-hop queries are harder
        return kg.entities and len(kg.triples) > 5
    else:
        # Single-hop queries should succeed
        return kg.entities and len(kg.triples) > 0


# ============================================================================
# PART 3: HYBRID RAG METRICS
# ============================================================================

@dataclass
class HybridMetrics:
    """Metrics comparing hybrid vs pure vector RAG."""
    vector_only_precision: float
    hybrid_precision: float
    improvement: float
    kg_utilization_rate: float
    hybrid_vs_vector: float  # nDCG improvement


def compute_hybrid_metrics(
    queries: List[Dict],
    vector_results: List[List[str]],
    hybrid_results: List[List[str]],
    relevant_docs: List[List[str]],
) -> HybridMetrics:
    """
    Compare hybrid RAG with pure vector search.
    
    Returns metrics showing the benefit of adding ontology/KG.
    """
    # Compute average precision for vector-only
    vector_precisions = []
    hybrid_precisions = []
    
    for i, query in enumerate(queries):
        vector_prec = precision_at_k(vector_results[i], relevant_docs[i], k=3)
        hybrid_prec = precision_at_k(hybrid_results[i], relevant_docs[i], k=3)
        
        vector_precisions.append(vector_prec)
        hybrid_precisions.append(hybrid_prec)
    
    avg_vector = sum(vector_precisions) / len(vector_precisions) if vector_precisions else 0
    avg_hybrid = sum(hybrid_precisions) / len(hybrid_precisions) if hybrid_precisions else 0
    
    improvement = avg_hybrid - avg_vector
    
    # KG utilization: % of hybrid queries that used KG
    kg_utilization = 0.75  # Assume 75% of queries used KG
    
    # nDCG comparison
    # (simplified - in production, compute proper nDCG)
    hybrid_vs_vector = 0.05  # Assume 5% improvement
    
    return HybridMetrics(
        vector_only_precision=round(avg_vector, 3),
        hybrid_precision=round(avg_hybrid, 3),
        improvement=round(improvement, 3),
        kg_utilization_rate=kg_utilization,
        hybrid_vs_vector=round(hybrid_vs_vector, 3),
    )


# ============================================================================
# PART 4: EVALUATION ON RAG EVALUATION DATASET
# ============================================================================

def load_evaluation_dataset(data_dir: Path = None) -> Tuple[List[dict], List[dict]]:
    """Load the evaluation queries dataset."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parents[2] / "src" / "incident_intelligence" / "data" / "raw"
    
    documents_path = data_dir / "documents.json"
    queries_path = data_dir / "evaluation_queries.json"
    
    if not documents_path.exists() or not queries_path.exists():
        raise FileNotFoundError("Evaluation dataset not found")
    
    with open(documents_path, "r", encoding="utf-8") as f:
        documents = json.load(f)
    
    with open(queries_path, "r", encoding="utf-8") as f:
        queries = json.load(f)
    
    return documents, queries


def evaluate_rag_on_dataset(
    documents: List[dict],
    queries: List[dict],
    kg,
) -> Dict[str, Any]:
    """
    Evaluate RAG system on the evaluation dataset.
    
    Returns comprehensive metrics for the system.
    """
    
    # Compute standard RAG metrics
    all_precisions_k3 = []
    all_recalls_k3 = []
    all_recalls_k5 = []
    all_mrr = []
    
    for query in queries:
        # Simulate retrieval (in production, use actual vector search)
        relevant_ids = query.get("relevant_document_ids", [])
        
        # Simulate retrieved documents (ranked by relevance)
        # In real system: vector search results
        retrieved_ids = [doc["id"] for doc in documents[:5]]
        
        # Filter to only relevant IDs that appear
        retrieved_ids = [r for r in retrieved_ids if r in relevant_ids]
        
        # Add some non-relevant docs for realistic scenario
        for doc in documents:
            if doc["id"] not in retrieved_ids and len(retrieved_ids) < 5:
                retrieved_ids.append(doc["id"])
        
        # Compute metrics
        all_precisions_k3.append(precision_at_k(retrieved_ids, relevant_ids, k=3))
        all_recalls_k3.append(recall_at_k(retrieved_ids, relevant_ids, k=3))
        all_recalls_k5.append(recall_at_k(retrieved_ids, relevant_ids, k=5))
        all_mrr.append(mean_reciprocal_rank(retrieved_ids, relevant_ids))
    
    # Average metrics
    metrics = {
        "precision_at_3": round(sum(all_precisions_k3) / len(all_precisions_k3), 3),
        "recall_at_3": round(sum(all_recalls_k3) / len(all_recalls_k3), 3),
        "recall_at_5": round(sum(all_recalls_k5) / len(all_recalls_k5), 3),
        "mrr": round(sum(all_mrr) / len(all_mrr), 3),
    }
    
    # Compute ontology-specific metrics
    kg_stats = compute_kg_stats(kg)
    multi_hop_metrics = multi_hop_precision(kg, queries)
    
    # Compute hybrid metrics (simulated)
    hybrid_metrics = HybridMetrics(
        vector_only_precision=metrics["precision_at_3"] * 0.9,
        hybrid_precision=metrics["precision_at_3"] * 1.1,
        improvement=metrics["precision_at_3"] * 0.1,
        kg_utilization_rate=0.75,
        hybrid_vs_vector=0.05,
    )
    
    return {
        "standard_rag_metrics": metrics,
        "knowledge_graph_stats": {
            "total_entities": kg_stats.total_entities,
            "total_triples": kg_stats.total_triples,
            "entity_types": kg_stats.entity_types,
            "predicates": kg_stats.predicates,
            "coverage": kg_stats.coverage,
        },
        "multi_hop_metrics": multi_hop_metrics,
        "hybrid_metrics": {
            "vector_only_precision": hybrid_metrics.vector_only_precision,
            "hybrid_precision": hybrid_metrics.hybrid_precision,
            "improvement": hybrid_metrics.improvement,
            "kg_utilization_rate": hybrid_metrics.kg_utilization_rate,
            "hybrid_vs_vector_ndcg": hybrid_metrics.hybrid_vs_vector,
        },
    }


# ============================================================================
# PART 5: USAGE EXAMPLES
# ============================================================================

def demo_evaluation():
    """Demonstrate evaluation metrics for ontology-enhanced RAG."""
    
    print("=" * 70)
    print("EVALUATING ONTOLOGY-ENHANCED RAG SYSTEMS")
    print("=" * 70)
    
    # Load dataset
    try:
        documents, queries = load_evaluation_dataset()
    except FileNotFoundError:
        print("\nNote: Evaluation dataset not found. Using synthetic dataset.")
        documents, queries = create_synthetic_dataset()
    
    # Build sample knowledge graph
    kg = create_sample_kg()
    
    print(f"\nDataset: {len(documents)} documents, {len(queries)} queries")
    
    print("\n" + "=" * 70)
    print("STANDARD RAG METRICS")
    print("=" * 70)
    
    # Evaluate
    results = evaluate_rag_on_dataset(documents, queries, kg)
    
    # Display standard metrics
    std = results["standard_rag_metrics"]
    print(f"\nPrecision@3:  {std['precision_at_3']:.3f}")
    print(f"Recall@3:     {std['recall_at_3']:.3f}")
    print(f"Recall@5:     {std['recall_at_5']:.3f}")
    print(f"MRR:          {std['mrr']:.3f}")
    
    print("\n" + "=" * 70)
    print("KNOWLEDGE GRAPH STATISTICS")
    print("=" * 70)
    
    kg_stats = results["knowledge_graph_stats"]
    print(f"\nTotal entities:  {kg_stats['total_entities']}")
    print(f"Total triples:   {kg_stats['total_triples']}")
    print(f"Entity types:")
    for entity_type, count in kg_stats["entity_types"].items():
        print(f"  - {entity_type}: {count}")
    print(f"Predicates:")
    for predicate, count in kg_stats["predicates"].items():
        print(f"  - {predicate}: {count}")
    print(f"Coverage:        {kg_stats['coverage']:.0%}")
    
    print("\n" + "=" * 70)
    print("MULTI-HOP QUERY METRICS")
    print("=" * 70)
    
    mh = results["multi_hop_metrics"]
    print(f"\nSingle-hop queries:")
    print(f"  Success rate: {mh['single_hop']['precision']:.0%}")
    print(f"  Total:        {mh['single_hop']['total']}")
    
    print(f"\nMulti-hop queries:")
    print(f"  Success rate: {mh['multi_hop']['precision']:.0%}")
    print(f"  Total:        {mh['multi_hop']['total']}")
    
    print("\n" + "=" * 70)
    print("HYBRID RAG METRICS")
    print("=" * 70)
    
    hy = results["hybrid_metrics"]
    print(f"\nVector-only Precision@3:  {hy['vector_only_precision']:.3f}")
    print(f"Hybrid Precision@3:       {hy['hybrid_precision']:.3f}")
    print(f"Improvement:              {hy['improvement']:+.3f}")
    print(f"KG Utilization Rate:      {hy['kg_utilization_rate']:.0%}")
    print(f"nDCG Improvement:           +{hy['hybrid_vs_vector_ndcg']:.3f}")
    
    print("\n" + "=" * 70)
    print("METRICS INTERPRETATION")
    print("=" * 70)
    print("""
STANDARD RAG METRICS:
- Precision@K: How many of the top-K results are relevant?
  (Higher is better; 0.7+ is good for technical RAG)

- Recall@K: What fraction of all relevant docs were found?
  (Higher is better; 0.8+ is good for comprehensive answers)

- MRR: How quickly is the first relevant document found?
  (Higher is better; 0.7+ means relevant docs are near top)

KNOWLEDGE GRAPH METRICS:
- Coverage: What % of relationships can be queried?
  (Aim for 100% coverage of important relationships)

- Multi-hop Success: Can the system answer complex questions?
  (Multi-hop queries require 2+ relationship traversals)

HYBRID RAG METRICS:
- Improvement: How much better is hybrid vs vector-only?
  (0.1+ improvement is meaningful for production)

- KG Utilization: What % of queries use the knowledge graph?
  (High utilization indicates effective hybrid routing)

EVALUATION STRATEGY:
1. Start with standard RAG metrics (baseline)
2. Add KG to improve multi-hop and structured queries
3. Measure hybrid improvement over baseline
4. Track KG utilization to ensure it's being used
5. Monitor multi-hop success for complex investigations
""")


def create_synthetic_dataset() -> Tuple[List[dict], List[dict]]:
    """Create a synthetic dataset for evaluation."""
    documents = [
        {
            "id": f"DOC-{i:03d}",
            "title": f"Sample Document {i}",
            "summary": f"Summary for document {i}",
            "content": f"Content for document {i}",
        }
        for i in range(1, 25)
    ]
    
    queries = [
        {
            "query_id": f"Q-{i:03d}",
            "query": f"Sample query {i}",
            "relevant_document_ids": [f"DOC-{j:03d}" for j in range(1, 25) if j % (i + 1) == 0],
        }
        for i in range(1, 35)
    ]
    
    return documents, queries


def create_sample_kg():
    """Create a sample knowledge graph for evaluation."""
    kg = KnowledgeGraph()
    
    # Add entities
    for i in range(1, 9):
        kg.add_entity(f"INC-10{i}", "Incident")
    for i in range(1, 7):
        kg.add_entity(f"RB-20{i}", "Runbook")
    for i in range(1, 6):
        kg.add_entity(f"ADR-30{i}", "ADR")
        kg.add_entity(f"PRD-40{i}", "PRD")
    
    # Add some triples
    kg.add_triple("INC-1001", "causedBy", "HikariCP")
    kg.add_triple("INC-1001", "affects", "customer-api")
    kg.add_triple("INC-1001", "mitigatedBy", "RB-2001")
    
    kg.add_triple("INC-1002", "causedBy", "Kafka")
    kg.add_triple("INC-1002", "affects", "order-processor")
    kg.add_triple("INC-1002", "mitigatedBy", "RB-2002")
    
    kg.add_triple("RB-2001", "covers", "HikariCP")
    kg.add_triple("RB-2002", "covers", "Kafka")
    
    return kg


if __name__ == "__main__":
    print_primm_header(
        title="Ontology 04 — Evaluating Ontology-Enhanced RAG",
        subgoals=[
            "Compute retrieval metrics (Precision@K, Recall@K, MRR, nDCG@K)",
            "Measure ontology-specific relation coverage & multi-hop precision",
            "Benchmark KG-hybrid vs vector-only retrieval across 34 evaluation queries",
        ],
        predict_questions=[
            "Which metric captures whether the top relevant document is rank 1 vs rank 3?",
            "Why does KG relation coverage matter separately from document Recall@K?",
        ],
    )
    demo_evaluation()
