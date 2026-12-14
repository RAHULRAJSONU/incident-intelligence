"""
CONCEPT: Hybrid RAG with Ontology and Knowledge Graph
======================================================
This tutorial demonstrates combining vector-based RAG with ontology-based
reasoning for enhanced incident intelligence.

IMPLEMENTATION STRATEGY
=======================
1. Parse queries to detect intent (natural language vs structured)
2. Route to appropriate retrieval method:
   - NL queries → vector search
   - Structured queries → ontology traversal
   - Mixed queries → hybrid approach
3. Synthesize answers from both sources

Run: uv run python learn/ontology/03_hybrid_rag_with_ontology.py
"""

import re
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import print_primm_header


# ============================================================================
# PART 6: SAMPLE KNOWLEDGE GRAPH BUILDER (from tutorial 02)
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
    
    def get_objects(self, subject: str, predicate: str) -> List[str]:
        return [obj for sub, pred, obj in self.triples if sub == subject and pred == predicate]
    
    def get_subjects(self, predicate: str, object_: str) -> List[str]:
        return [sub for sub, pred, obj in self.triples if pred == predicate and obj == object_]


def build_sample_knowledge_graph() -> KnowledgeGraph:
    """Build a small sample knowledge graph for demonstration."""
    kg = KnowledgeGraph()
    
    kg.add_entity("INC-1001", "Incident", {
        "title": "Customer API latency spike and HikariCP exhaustion",
        "severity": "SEV-1",
    })
    kg.add_entity("INC-1002", "Incident", {
        "title": "Order processor Kafka consumer lag",
        "severity": "SEV-1",
    })
    kg.add_entity("RB-2001", "Runbook", {
        "title": "Diagnosing and Mitigating HikariCP Connection Pool Exhaustion",
    })
    kg.add_entity("RB-2002", "Runbook", {
        "title": "Resolving Kafka Consumer Lag and Rebalance Storms",
    })
    kg.add_entity("ADR-3002", "ADR", {
        "title": "Readiness probes MUST NOT include downstream DB health checks",
    })
    kg.add_entity("HikariCP", "Component", {"category": "connection_pool"})
    kg.add_entity("PostgreSQL", "Component", {"category": "database"})
    kg.add_entity("Kafka", "Component", {"category": "messaging"})
    kg.add_entity("customer-api", "Service", {"team": "platform-experience"})
    kg.add_entity("order-processor", "Service", {"team": "commerce"})
    
    kg.add_triple("INC-1001", "causedBy", "HikariCP")
    kg.add_triple("INC-1001", "causedBy", "PostgreSQL")
    kg.add_triple("INC-1001", "affects", "customer-api")
    kg.add_triple("INC-1001", "violates", "ADR-3002")
    kg.add_triple("INC-1001", "mitigatedBy", "RB-2001")
    
    kg.add_triple("INC-1002", "causedBy", "Kafka")
    kg.add_triple("INC-1002", "affects", "order-processor")
    kg.add_triple("INC-1002", "mitigatedBy", "RB-2002")
    
    kg.add_triple("RB-2001", "covers", "HikariCP")
    kg.add_triple("RB-2001", "covers", "PostgreSQL")
    kg.add_triple("RB-2002", "covers", "Kafka")
    
    kg.add_triple("ADR-3002", "governs", "customer-api")
    
    return kg


# ============================================================================
# PART 1: QUERY INTENT CLASSIFICATION
# ============================================================================

class QueryIntent(Enum):
    NATURAL_LANGUAGE = "natural_language"
    STRUCTURED = "structured"
    HYBRID = "hybrid"


def classify_query_intent(query: str) -> Tuple[QueryIntent, dict]:
    """
    Classify a query and extract intent parameters.
    
    Returns:
        (intent, parameters)
        - intent: QueryIntent enum
        - parameters: dict with extracted parameters (if any)
    """
    query_lower = query.lower()
    
    # Structured query patterns
    structured_patterns = {
        "incidents_caused_by_component": r"(find\s+)?incidents\s+(caused\s+)?by\s+(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)",
        "incidents_affecting_service": r"(find\s+)?incidents\s+(affecting|affects)\s+(customer-api|order-processor|billing-engine|auth-token-service)",
        "runbooks_for_component": r"(find\s+)?runbooks\s+(for|cover)\s+(HikariCP|PostgreSQL|Redis|Kafka)",
        "policies_violated": r"(find\s+)?policies\s+(violated|violates)\s+(INC-\d+)",
        "incidents_similar_to": r"(find\s+)?incidents\s+(similar|like)\s+(INC-\d+)",
        "caused_by_and_violates": r"(find\s+)?incidents\s+(caused\s+)?by\s+(\w+)\s+(and\s+)?violates?\s+(ADR|PRD)-\d+",
    }
    
    matched = False
    parameters = {}
    
    for pattern_name, pattern in structured_patterns.items():
        match = re.search(pattern, query_lower)
        if match:
            matched = True
            parameters["pattern"] = pattern_name
            parameters["matched"] = match.group(0)
    
    if matched:
        return QueryIntent.STRUCTURED, parameters
    
    # Check for hybrid queries (natural language + structured elements)
    if re.search(r"(INC-\d+|ADR-\d+|RB-\d+|PRD-\d+)", query):
        return QueryIntent.HYBRID, {"entities": re.findall(r"(INC-\d+|ADR-\d+|RB-\d+|PRD-\d+)", query)}
    
    return QueryIntent.NATURAL_LANGUAGE, {}


# ============================================================================
# PART 2: STRUCTURED QUERY HANDLERS
# ============================================================================

@dataclass
class QueryResult:
    """Result from query execution."""
    sources: List[str]  # Document IDs or knowledge graph entities
    facts: List[str]    # Extracted facts
    confidence: float   # 0.0 to 1.0
    method: str         # "vector_search", "kg_traversal", "llm_judgment"
    reasoning: str      # Explanation of how result was obtained


def query_knowledge_graph(kg, intent: QueryIntent, parameters: dict) -> QueryResult:
    """Execute a structured query against the knowledge graph."""
    
    if intent == QueryIntent.STRUCTURED:
        pattern = parameters.get("pattern", "")
        
        if "incidents_caused_by_component" in pattern:
            # Extract component name from query
            components = re.findall(r"\b(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)\b", parameters.get("matched", ""))
            if components:
                component = components[0]
                incidents = kg.get_subjects("causedBy", component) if hasattr(kg, 'get_subjects') else []
                return QueryResult(
                    sources=incidents,
                    facts=[f"Found {len(incidents)} incidents caused by {component}"],
                    confidence=0.95,
                    method="kg_traversal",
                    reasoning=f"Traversed 'causedBy' relationships from component '{component}'"
                )
        
        elif "incidents_affecting_service" in pattern:
            services = re.findall(r"\b(customer-api|order-processor|billing-engine|auth-token-service)\b", parameters.get("matched", ""))
            if services:
                service = services[0]
                incidents = kg.get_subjects("affects", service) if hasattr(kg, 'get_subjects') else []
                return QueryResult(
                    sources=incidents,
                    facts=[f"Found {len(incidents)} incidents affecting {service}"],
                    confidence=0.95,
                    method="kg_traversal",
                    reasoning=f"Traversed 'affects' relationships to service '{service}'"
                )
        
        elif "runbooks_for_component" in pattern:
            components = re.findall(r"\b(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)\b", parameters.get("matched", ""))
            if components:
                component = components[0]
                runbooks = kg.get_subjects("covers", component) if hasattr(kg, 'get_subjects') else []
                return QueryResult(
                    sources=runbooks,
                    facts=[f"Found {len(runbooks)} runbooks covering {component}"],
                    confidence=0.95,
                    method="kg_traversal",
                    reasoning=f"Traversed 'covers' relationships to component '{component}'"
                )
        
        elif "policies_violated" in pattern:
            incidents = re.findall(r"\b(INC-\d+)\b", parameters.get("matched", ""))
            if incidents:
                incident = incidents[0]
                policies = kg.get_objects(incident, "violates") if hasattr(kg, 'get_objects') else []
                return QueryResult(
                    sources=policies,
                    facts=[f"Found {len(policies)} policies violated by {incident}"],
                    confidence=0.95,
                    method="kg_traversal",
                    reasoning=f"Traversed 'violates' relationships from incident '{incident}'"
                )
    
    return QueryResult(
        sources=[],
        facts=["No structured query matched"],
        confidence=0.0,
        method="none",
        reasoning="Query intent not recognized for structured traversal"
    )


def query_vector_store(query: str, documents: List[dict], top_k: int = 5) -> QueryResult:
    """Execute a natural language query against vector store (simulated)."""
    
    # Simulate vector search with keyword matching
    query_lower = query.lower()
    scored_docs = []
    
    for doc in documents:
        # Score based on keyword overlap
        text = f"{doc.get('title', '')} {doc.get('summary', '')} {doc.get('content', '')}".lower()
        score = sum(1 for word in query_lower.split() if word in text)
        
        if score > 0:
            scored_docs.append((score, doc))
    
    scored_docs.sort(key=lambda x: -x[0])
    top_docs = scored_docs[:top_k]
    
    if top_docs:
        return QueryResult(
            sources=[doc["id"] for score, doc in top_docs],
            facts=[f"Vector search returned {len(top_docs)} relevant documents"],
            confidence=0.85,
            method="vector_search",
            reasoning=f"Keyword similarity search with {len(query.split())} query terms"
        )
    
    return QueryResult(
        sources=[],
        facts=["No documents matched query keywords"],
        confidence=0.0,
        method="vector_search",
        reasoning="No keyword overlap found"
    )


# ============================================================================
# PART 3: HYBRID QUERY EXECUTION
# ============================================================================

def execute_hybrid_query(
    query: str,
    kg,
    documents: List[dict]
) -> Dict[str, Any]:
    """
    Execute a hybrid query using both vector search and knowledge graph.
    
    Strategy:
    1. Classify query intent
    2. Execute appropriate retrieval methods
    3. Combine and deduplicate results
    4. Synthesize answer with LLM (simulated)
    """
    
    # Step 1: Classify intent
    intent, parameters = classify_query_intent(query)
    print(f"Query intent: {intent.value}")
    print(f"Parameters: {parameters}")
    
    # Step 2: Execute retrieval
    results = {}
    
    if intent == QueryIntent.STRUCTURED:
        kg_result = query_knowledge_graph(kg, intent, parameters)
        results["kg"] = kg_result
        print(f"KG result: {kg_result.facts}")
        
    elif intent == QueryIntent.HYBRID:
        # Both vector and KG
        kg_result = query_knowledge_graph(kg, intent, parameters)
        vector_result = query_vector_store(query, documents)
        
        results["kg"] = kg_result
        results["vector"] = vector_result
        print(f"KG result: {kg_result.facts}")
        print(f"Vector result: {vector_result.facts}")
        
    else:  # NATURAL_LANGUAGE
        vector_result = query_vector_store(query, documents)
        results["vector"] = vector_result
        print(f"Vector result: {vector_result.facts}")
    
    # Step 3: Combine results (deduplicate by document ID)
    all_sources = set()
    for method, result in results.items():
        all_sources.update(result.sources)
    
    # Step 4: Synthesize answer (simulated)
    synthesized = synthesize_answer(query, all_sources, documents, results)
    
    return {
        "query": query,
        "intent": intent.value,
        "retrieved_documents": list(all_sources),
        "sources_by_method": {method: result.sources for method, result in results.items()},
        "answer": synthesized["answer"],
        "confidence": synthesized["confidence"],
        "reasoning": synthesized["reasoning"],
    }


def synthesize_answer(
    query: str,
    document_ids: List[str],
    documents: List[dict],
    results: dict
) -> Dict[str, Any]:
    """Synthesize an answer from retrieved documents and KG facts."""
    
    # Find document content
    doc_by_id = {doc["id"]: doc for doc in documents}
    relevant_docs = [doc_by_id[doc_id] for doc_id in document_ids if doc_id in doc_by_id]
    
    if not relevant_docs:
        return {
            "answer": "I couldn't find any relevant documents for your query.",
            "confidence": 0.0,
            "reasoning": "No documents matched the query"
        }
    
    # Extract key facts
    facts = []
    for doc in relevant_docs[:3]:  # Use top 3 documents
        facts.append(f"[{doc['id']}] {doc.get('summary', 'No summary')}")
    
    # Check KG results for additional context
    kg_result = results.get("kg")
    if kg_result and kg_result.facts:
        facts.extend(kg_result.facts[:2])
    
    # Synthesize answer (simplified simulation)
    answer = generate_answer(query, facts, relevant_docs[0] if relevant_docs else None)
    
    # Calculate confidence
    confidence = calculate_confidence(query, facts, results)
    
    # Build reasoning
    reasoning = build_reasoning(query, results, relevant_docs)
    
    return {
        "answer": answer,
        "confidence": confidence,
        "reasoning": reasoning,
    }


def generate_answer(query: str, facts: List[str], primary_doc: dict = None) -> str:
    """Generate a synthesized answer from facts."""
    
    if not facts:
        return "I couldn't find any relevant information for your query."
    
    # Simple template-based synthesis (in production, use LLM)
    question_lower = query.lower()
    
    if "incidents" in question_lower and "caused by" in question_lower:
        return f"Based on the knowledge graph, incidents caused by the specified component have been identified."
    elif "runbook" in question_lower:
        return f"The following runbooks were found relevant: {', '.join(f[:50] + '...' if len(f) > 50 else f for f in facts[:2])}"
    elif "similar" in question_lower:
        return f"Based on the knowledge graph structure, similar incidents share common root causes and affected services."
    else:
        # Generic synthesis
        return f"Based on {len(facts)} relevant sources, the answer includes: {'; '.join(f[:100] for f in facts[:2])}"


def calculate_confidence(query: str, facts: List[str], results: dict) -> float:
    """Calculate confidence score for the answer."""
    
    base_confidence = 0.5
    
    # Boost confidence based on results
    if results.get("kg") and results["kg"].confidence > 0.5:
        base_confidence += 0.2
    if results.get("vector") and results["vector"].confidence > 0.5:
        base_confidence += 0.2
    if len(facts) > 0:
        base_confidence += 0.1
    
    return min(1.0, base_confidence)


def build_reasoning(query: str, results: dict, documents: List[dict]) -> str:
    """Build an explanation of how the answer was derived."""
    
    reasoning_parts = []
    
    if results.get("kg"):
        kg = results["kg"]
        reasoning_parts.append(f"Knowledge graph traversal: {kg.reasoning}")
    
    if results.get("vector"):
        vector = results["vector"]
        reasoning_parts.append(f"Vector search: {vector.reasoning}")
    
    if documents:
        doc_ids = [doc["id"] for doc in documents[:2]]
        reasoning_parts.append(f"Source documents: {', '.join(doc_ids)}")
    
    return "; ".join(reasoning_parts) if reasoning_parts else "No reasoning available"


# ============================================================================
# PART 4: ONTOLOGY-ENHANCED QUERY REWRITING
# ============================================================================

def rewrite_query_with_ontology(query: str, ontology: dict) -> List[str]:
    """
    Rewrite a natural language query using ontology terms.
    
    Example:
    "Show me connection pool problems" 
    → ["connection pool exhaustion", "HikariCP", "pool saturation"]
    """
    
    # Simple ontology-based expansion
    expansions = {
        "connection pool": ["HikariCP", "connection pool exhaustion", "pool saturation", "maximumPoolSize"],
        "cache": ["Redis", "cache miss", "cache stampede", "cache hit ratio"],
        "kafka": ["consumer lag", "rebalance storm", "consumer group", "topic"],
        "database": ["PostgreSQL", "Aurora", "slow query", "lock contention", "connection"],
        "jvm": ["heap", "OOMKilled", "virtual thread", "ThreadLocal"],
        "circuit breaker": ["Resilience4j", "circuit breaker", "OPEN state", "failure rate"],
        "rate limit": ["quota", "throttle", "token bucket", "rate limiting"],
    }
    
    rewritten_queries = [query]
    query_lower = query.lower()
    
    for concept, terms in expansions.items():
        if concept in query_lower:
            rewritten_queries.extend(terms)
    
    return list(set(rewritten_queries))  # Deduplicate


# ============================================================================
# PART 5: USAGE EXAMPLES
# ============================================================================

# Mock documents
MOCK_DOCUMENTS = [
    {
        "id": "INC-1001",
        "title": "Customer API latency spike and HikariCP exhaustion",
        "summary": "HikariCP connection pool exhaustion caused by unindexed JPA query",
        "content": "...",
        "tags": ["hikaricp", "connection-pool", "PostgreSQL"],
    },
    {
        "id": "INC-1002",
        "title": "Order processor Kafka consumer lag",
        "summary": "Kafka consumer lag due to slow PostgreSQL processing",
        "content": "...",
        "tags": ["kafka", "consumer-lag", "PostgreSQL"],
    },
    {
        "id": "RB-2001",
        "title": "HikariCP Connection Pool Runbook",
        "summary": "Procedures for resolving HikariCP pool exhaustion",
        "content": "...",
        "tags": ["hikaricp", "connection-pool"],
    },
    {
        "id": "ADR-3002",
        "title": "Readiness probes policy",
        "summary": "Readiness probes must not include database health checks",
        "content": "...",
        "tags": ["kubernetes", "readiness-probe"],
    },
]


def demo_hybrid_rag():
    """Demonstrate hybrid RAG with ontology and knowledge graph."""
    
    print("=" * 70)
    print("HYBRID RAG WITH ONTOLOGY AND KNOWLEDGE GRAPH")
    print("=" * 70)
    
    # Build sample knowledge graph
    kg = build_sample_knowledge_graph()
    
    print("\n" + "=" * 70)
    print("QUERY INTENT CLASSIFICATION")
    print("=" * 70)
    
    test_queries = [
        "Find incidents caused by HikariCP",
        "What runbooks cover PostgreSQL?",
        "Show me similar incidents to INC-1001",
        "What caused the customer API latency spike?",
        "Find incidents that violated ADR-3002",
        "How do I resolve HikariCP connection pool issues?",
    ]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        intent, params = classify_query_intent(query)
        print(f"  Intent: {intent.value}")
        print(f"  Params: {params}")
    
    print("\n" + "=" * 70)
    print("HYBRID QUERY EXECUTION")
    print("=" * 70)
    
    # Test queries with hybrid execution
    hybrid_queries = [
        "What are the root causes of incidents similar to INC-1001?",
        "Show me runbooks for components that caused INC-1001",
        "What policies were violated by incidents caused by PostgreSQL?",
    ]
    
    for query in hybrid_queries:
        print(f"\n{'-' * 60}")
        print(f"Query: '{query}'")
        print(f"{'-' * 60}")
        
        result = execute_hybrid_query(query, kg, MOCK_DOCUMENTS)
        
        print(f"\nRetrieved documents: {result['retrieved_documents']}")
        print(f"\nAnswer: {result['answer']}")
        print(f"Confidence: {result['confidence']:.2f}")
        print(f"Reasoning: {result['reasoning']}")
    
    print("\n" + "=" * 70)
    print("QUERY REWRITING WITH ONTOLOGY")
    print("=" * 70)
    
    original_queries = [
        "connection pool problems",
        "cache issues in Redis",
        "Kafka consumer problems",
    ]
    
    for query in original_queries:
        rewritten = rewrite_query_with_ontology(query, {})
        print(f"\nOriginal:  '{query}'")
        print(f"Rewritten: {rewritten}")
    
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print("""
1. HYBRID RAG BENEFITS:
   - Vector search handles natural language, semantic queries
   - Knowledge graph handles structured, relationship-based queries
   - Combined approach covers more query patterns
   - Improved accuracy through cross-validation

2. QUERY ROUTING STRATEGY:
   - Detect intent first (natural vs structured)
   - Use structured queries for precise, repeatable questions
   - Use vector search for exploratory, semantic queries
   - Combine both for complex, multi-hop queries

3. ONTOLOGY-ENHANCED SEARCH:
   - Expand queries using domain knowledge
   - Map user terms to canonical terminology
   - Support query rewriting for better retrieval

4. IMPLEMENTATION PATH:
   - Phase 1: Intent classification (done)
   - Phase 2: Query routing (done)
   - Phase 3: KG population from documents (done)
   - Phase 4: LLM integration for answer synthesis
   - Phase 5: Confidence scoring and reasoning

5. PRODUCTION CONSIDERATIONS:
   - Cache frequently used knowledge graphs
   - Use graph database for large-scale KG
   - Parallelize vector and KG queries
   - Implement query timeout and fallback
""")


if __name__ == "__main__":
    print_primm_header(
        title="Ontology 03 — Hybrid RAG (Vector + Knowledge Graph Routing)",
        subgoals=[
            "Detect query intent (natural_language vs structured vs hybrid)",
            "Route structured queries to KG traversal and semantic queries to vector search",
            "Fuse results cleanly with domain query expansion",
        ],
        predict_questions=[
            "Which query routes strictly to KG traversal vs hybrid vector+KG?",
            "How does ontology query expansion boost recall for synonyms like 'connection pool'?",
        ],
    )
    demo_hybrid_rag()
