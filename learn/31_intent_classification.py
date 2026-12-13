"""
CONCEPT: Intent Classification with Jev Model
=============================================
This tutorial demonstrates how to classify user queries into intent categories
to route them to appropriate retrieval methods in a hybrid RAG system.

Why Intent Classification?
==========================
- Natural language queries → Vector search (semantic similarity)
- Structured queries → Knowledge graph traversal (explicit relationships)
- Hybrid queries → Both methods combined
- General queries → General RAG or knowledge base

Run: uv run python learn/31_intent_classification.py
Requires: TYPESAFE_API_KEY in .env (for Jev model classification)
"""

from incident_intelligence.intent.classifier import IntentClassifier, default_classifier
from incident_intelligence.intent.router import IntentRouter, default_router
from incident_intelligence.intent.types import QueryIntent


# ============================================================================
# PART 1: QUERY INTENT CATEGORIES
# ============================================================================

QUERY_INTENTS = """
Query Intent Categories:
-------------------------

1. NATURAL LANGUAGE
   - Exploratory, open-ended questions
   - "What caused the customer API latency spike?"
   - "How do I diagnose HikariCP issues?"
   - "Show me recent incidents"
   - → Route to: Vector search (semantic similarity)

2. STRUCTURED
   - Explicit entity references (INC-xxx, ADR-xxx, RB-xxx, PRD-xxx)
   - Component names (HikariCP, PostgreSQL, Redis, Kafka)
   - Service names (customer-api, order-processor)
   - "Find incidents caused by HikariCP"
   - "What runbooks cover PostgreSQL?"
   - "Show me incidents affecting customer-api"
   - → Route to: Knowledge graph traversal (explicit relationships)

3. HYBRID
   - Mix of natural language and structured entities
   - "Find incidents similar to INC-1001 that affected billing-engine"
   - "Show me runbooks for components that caused INC-1001"
   - → Route to: Hybrid (vector + KG)

4. GENERAL
   - General knowledge questions
   - "What is a connection pool?"
   - "How does Redis work?"
   - → Route to: General RAG or knowledge base

5. ROUTING
   - Questions about the routing system itself
   - "How does intent classification work?"
   - "What retrieval method should I use?"
   - → Route to: Documentation or routing explanation
"""


# ============================================================================
# PART 2: SAMPLE QUERIES FOR DEMONSTRATION
# ============================================================================

SAMPLE_QUERIES = [
    # Structured queries
    "Find incidents caused by HikariCP",
    "What runbooks cover PostgreSQL?",
    "Show me incidents affecting customer-api",
    "Find incidents similar to INC-1001",
    "What policies were violated by incidents caused by PostgreSQL?",
    
    # Natural language queries
    "What caused the customer API latency spike?",
    "How do I diagnose HikariCP connection pool issues?",
    "Show me recent SEV-1 incidents",
    "What are common root causes in incident postmortems?",
    
    # Hybrid queries
    "Find incidents similar to INC-1001 that affected billing-engine",
    "Show me runbooks for components that caused INC-1001",
    "What are the root causes of incidents caused by PostgreSQL that affected order-processor?",
    
    # General queries
    "What is a connection pool?",
    "How does Redis caching work?",
    "What is a circuit breaker pattern?",
]


# ============================================================================
# PART 3: DEMONSTRATION
# ============================================================================

def demo_rule_based_classification():
    """Demonstrate rule-based intent classification."""
    
    print("=" * 70)
    print("RULE-BASED INTENT CLASSIFICATION")
    print("=" * 70)
    print("\nThis uses pattern matching to classify queries without API calls.")
    print("Fast (zero cost) but limited to known patterns.\n")
    
    for query in SAMPLE_QUERIES[:5]:  # Show first 5 queries
        intent, metadata = default_classifier.classify(query)
        print(f"Query: '{query}'")
        print(f"  Intent: {intent}")
        print(f"  Confidence: {metadata.get('confidence', 'N/A')}")
        print(f"  Entities: {metadata.get('entities', [])}")
        print(f"  Reasoning: {metadata.get('reasoning', '')}")
        print()


def demo_full_classification():
    """Demonstrate full classification with Jev model."""
    
    print("\n" + "=" * 70)
    print("FULL CLASSIFICATION WITH JEV MODEL")
    print("=" * 70)
    print("\nThis uses Jev model for accurate classification.")
    print("May fall back to rule-based if Jev is unavailable.\n")
    
    for query in SAMPLE_QUERIES[:5]:  # Show first 5 queries
        classification = default_classifier.classify_with_confidence(query)
        print(f"Query: '{query}'")
        print(f"  Intent: {classification['intent']}")
        print(f"  Overall Confidence: {classification['confidence']:.2f}")
        print(f"  Confidence Breakdown: {classification['confidence_breakdown']}")
        print(f"  Entities: {classification['entities']}")
        print(f"  Method: {classification['method']}")
        print(f"  Reasoning: {classification['reasoning']}")
        print()


def demo_routing():
    """Demonstrate query routing based on intent."""
    
    print("\n" + "=" * 70)
    print("QUERY ROUTING")
    print("=" * 70)
    print("\nRouting strategy:")
    print("  structured -> kg_traversal (knowledge graph)")
    print("  natural_language -> vector_search")
    print("  hybrid -> hybrid (both methods)")
    print("  general -> vector_search")
    print()
    
    test_queries = [
        "Find incidents caused by HikariCP",
        "What caused the customer API latency spike?",
        "Show me runbooks for components that caused INC-1001",
        "What is a connection pool?",
    ]
    
    for query in test_queries:
        routing_result = default_router.route(query)
        print(f"Query: '{query}'")
        print(f"  -> Retrieval method: {routing_result.retrieval_method}")
        print(f"  Intent: {routing_result.intent}")
        print(f"  Confidence: {routing_result.confidence:.2f}")
        print(f"  Entities: {routing_result.entities}")
        print(f"  Reasoning: {routing_result.reasoning}")
        print()


def demo_rerouting_analysis():
    """Demonstrate how to analyze rerouting decisions."""
    
    print("\n" + "=" * 70)
    print("REROUTING ANALYSIS")
    print("=" * 70)
    print("\nThis shows how the router can adjust when certain methods are unavailable.\n")
    
    # Simulate unavailable methods
    test_scenarios = [
        {
            "query": "Find incidents caused by HikariCP",
            "available_methods": ["vector_search", "hybrid"],  # No kg_traversal
        },
        {
            "query": "What caused the customer API latency spike?",
            "available_methods": ["kg_traversal", "hybrid"],  # No vector_search
        },
    ]
    
    for scenario in test_scenarios:
        routing = default_router.route_with_options(
            scenario["query"],
            {"available_methods": scenario["available_methods"]}
        )
        print(f"Query: '{routing['query']}'")
        print(f"  Original intent: {routing['intent']}")
        print(f"  Preferred method: kg_traversal (for structured queries)")
        print(f"  Available methods: {scenario['available_methods']}")
        print(f"  Final method: {routing['retrieval_method']}")
        print(f"  Reason: {routing['reasoning']}")
        print()


# ============================================================================
# PART 4: CONFIGURATION
# ============================================================================

def demo_configuration():
    """Demonstrate classifier configuration."""
    
    print("\n" + "=" * 70)
    print("CLASSIFIER CONFIGURATION")
    print("=" * 70)
    print()
    
    # Default classifier uses Jev model if available
    print("Default classifier configuration:")
    print("  Jev model: jev/classifier-medium")
    print("  Temperature: 0.0 (deterministic)")
    print("  Max retries: 2")
    print("  Fallback chain: enabled")
    print()
    
    # Custom configuration
    print("Custom configuration example:")
    print("""
    from incident_intelligence.intent.classifier import IntentClassifier
    
    custom_classifier = IntentClassifier(config={
        "jev_model": "jev/classifier-small",  # Faster, cheaper
        "temperature": 0.1,
        "max_retries": 3,
        "fallback_chain": True,
    })
    
    # Use custom classifier
    intent, metadata = custom_classifier.classify("Find incidents caused by HikariCP")
    """)
    print()


# ============================================================================
# PART 5: INTEGRATION WITH HYBRID RAG
# ============================================================================

INTEGRATION_EXAMPLE = """
# Integration example with hybrid RAG

from incident_intelligence.intent.router import default_router
from incident_intelligence.retrieval.vector_search import vector_search
from incident_intelligence.retrieval.kg_traversal import kg_traversal

def hybrid_rag_query(query: str):
    \"\"\"Execute a hybrid RAG query with intent-based routing.\"\"\"
    
    # Step 1: Classify and route
    routing = default_router.route(query)
    
    # Step 2: Execute appropriate retrieval
    if routing.retrieval_method == "vector_search":
        results = vector_search(query, top_k=5)
        
    elif routing.retrieval_method == "kg_traversal":
        results = kg_traversal(query, entities=routing.entities, top_k=5)
        
    elif routing.retrieval_method == "hybrid":
        # Run both methods in parallel
        vector_results = vector_search(query, top_k=3)
        kg_results = kg_traversal(query, entities=routing.entities, top_k=3)
        
        # Combine and deduplicate
        results = combine_results(vector_results, kg_results)
    
    # Step 3: Generate answer
    answer = generate_answer(query, results)
    
    return {
        "query": query,
        "retrieval_method": routing.retrieval_method,
        "intent": routing.intent,
        "confidence": routing.confidence,
        "results": results,
        "answer": answer,
    }
"""


def demo_integration():
    """Show integration example with hybrid RAG."""
    
    print("\n" + "=" * 70)
    print("INTEGRATION WITH HYBRID RAG")
    print("=" * 70)
    print()
    print(INTEGRATION_EXAMPLE)
    print()


# ============================================================================
# PART 6: PERFORMANCE CONSIDERATIONS
# ============================================================================

PERFORMANCE_CONSIDERATIONS = """
Performance Considerations:
---------------------------

1. CACHE RESULTS
   - Intent classification is deterministic per query
   - Cache results to avoid redundant API calls
   - Use Redis or in-memory cache with query as key

2. BATCH CLASSIFICATION
   - Classify multiple queries in parallel
   - Reduce total latency for query batches

3. FALLBACK CHAIN
   - Try fast rule-based first (zero cost)
   - Only call Jev model if rule-based is uncertain
   - Fallback to heuristics if all else fails

4. CONFIDENCE THRESHOLDS
   - Low confidence (< 0.7) -> route conservatively
   - Default to vector_search for safety
   - Log uncertain classifications for review

5. METRICS TO TRACK
   - Classification latency (p50, p95, p99)
   - Intent distribution (how many of each type?)
   - Confidence score distribution
   - API error rate for Jev model


Example implementation:
-----------------------

from functools import lru_cache
from incident_intelligence.intent.router import default_router

@lru_cache(maxsize=1000)
def cached_route(query: str):
    \"\"\"Cached routing to avoid redundant API calls.\"\"\"
    return default_router.route(query)

def route_query(query: str):
    \"\"\"Route query with caching.\"\"\"
    result = cached_route(query)
    
    # Log uncertain classifications
    if result.confidence < 0.7:
        log_ambiguous_query(query, result)
    
    return result
"""


def demo_performance():
    """Show performance optimization strategies."""
    
    print("\n" + "=" * 70)
    print("PERFORMANCE OPTIMIZATION")
    print("=" * 70)
    print()
    print(PERFORMANCE_CONSIDERATIONS)
    print()


# ============================================================================
# PART 7: TESTING AND VALIDATION
# ============================================================================

TEST_CASES = [
    # (query, expected_intent, confidence_threshold)
    ("Find incidents caused by HikariCP", "structured", 0.8),
    ("What caused the customer API latency spike?", "natural_language", 0.7),
    ("Show me runbooks for INC-1001", "hybrid", 0.6),
    ("What is a connection pool?", "general", 0.8),
    ("Find incidents similar to INC-1001", "structured", 0.8),
]


def demo_testing():
    """Demonstrate testing approach."""
    
    print("\n" + "=" * 70)
    print("TESTING AND VALIDATION")
    print("=" * 70)
    print()
    
    print("Test cases:")
    for query, expected, threshold in TEST_CASES:
        result = default_router.route(query)
        
        status = "PASS" if result.intent == expected else "FAIL"
        passed = result.confidence >= threshold
        
        print(f"{status} Query: '{query}'")
        print(f"   Expected: {expected}, Got: {result.intent}")
        print(f"   Confidence: {result.confidence:.2f} (threshold: {threshold})")
        print(f"   Method: {result.retrieval_method}")
        print()
    
    print("Recommended test coverage:")
    print("  - Each intent category (4+ test cases)")
    print("  - Edge cases (ambiguous queries, typos)")
    print("  - Performance tests (latency, error handling)")
    print("  - Integration tests (end-to-end routing)")
    print()


# ============================================================================
# PART 8: SUMMARY
# ============================================================================

def demo_summary():
    """Show summary of intent classification."""
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()
    print("""
INTENT CLASSIFICATION enables intelligent query routing in hybrid RAG systems:

1. TYPES OF INTENT
   - structured: Explicit entities -> KG traversal
   - natural_language: Open-ended -> Vector search
   - hybrid: Mixed -> Both methods
   - general: General knowledge -> RAG

2. CLASSIFICATION APPROACH
   - Rule-based (fast, zero cost) -> Jev model (accurate) -> Fallback
   - Confidence scoring for uncertain cases
   - Reasoning trace for debugging

3. ROUTING STRATEGY
   - structured -> kg_traversal
   - natural_language -> vector_search
   - hybrid -> hybrid (both)
   - general -> vector_search

4. PERFORMANCE
   - Cache classification results
   - Use fallback chain for reliability
   - Monitor confidence scores
   - Log ambiguous queries

5. INTEGRATION
   - Use default_classifier and default_router for convenience
   - Configure custom classifier for specialized needs
   - Integrate with retrieval methods (vector, KG, hybrid)

6. PRODUCTION CONSIDERATIONS
   - Track classification latency and accuracy
   - Monitor intent distribution for model tuning
   - Implement fallback mechanisms for API failures
   - Log confidence scores for quality monitoring
""")


# ============================================================================
# MAIN: Run demonstrations
# ============================================================================

def main():
    """Run all demonstrations."""
    
    print("\n" + "=" * 70)
    print("INTENT CLASSIFICATION WITH JEV MODEL")
    print("=" * 70)
    print()
    print("This tutorial demonstrates intent classification for hybrid RAG systems.")
    print("It uses Jev model for accurate classification with rule-based fallback.\n")
    
    demo_rule_based_classification()
    demo_full_classification()
    demo_routing()
    demo_rerouting_analysis()
    demo_configuration()
    demo_integration()
    demo_performance()
    demo_testing()
    demo_summary()


if __name__ == "__main__":
    main()
