"""
CONCEPT: Intent Classification & Hybrid Query Routing
===================================================
Companion conceptual notes: learn/31_intent_classification_README.md

Run: uv run python learn/31_intent_classification.py
"""

from incident_intelligence.intent.classifier import IntentClassifier, default_classifier
from incident_intelligence.intent.router import IntentRouter, default_router
from incident_intelligence.intent.types import QueryIntent

try:
    from learn._common import print_primm_header
except ModuleNotFoundError:
    from _common import print_primm_header


# Intent category table moved to learn/31_intent_classification_README.md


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
    """Demonstrate custom classifier instantiation."""
    custom = IntentClassifier(config={"temperature": 0.0, "fallback_chain": True})
    intent, meta = custom.classify("Find incidents caused by HikariCP")
    print(f"Custom classifier -> intent={intent}, entities={meta.get('entities', [])}")
    print("See learn/31_intent_classification_README.md for integration & caching patterns.")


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
    failures = []
    for query, expected, threshold in TEST_CASES:
        result = default_router.route(query)
        
        ok = (result.intent == expected) and (result.confidence >= threshold)
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures.append((query, expected, result.intent, result.confidence))
        
        print(f"{status} Query: '{query}'")
        print(f"   Expected: {expected}, Got: {result.intent}")
        print(f"   Confidence: {result.confidence:.2f} (threshold: {threshold})")
        print(f"   Method: {result.retrieval_method}")
        print()

    assert not failures, f"Intent test failures: {failures}"
    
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
    print_primm_header(
        title="31 — Intent Classification & Hybrid Query Routing",
        subgoals=[
            "Extract entities (INC-xxx, ADR-xxx, services) & match rule patterns",
            "Classify intent (structured, natural_language, hybrid, general)",
            "Map intent + confidence to kg_traversal, vector_search, or hybrid route",
        ],
        predict_questions=[
            "Why must 'What is a connection pool?' route to 'general' even if no ID is present?",
            "Why does adding both an entity ID ('INC-1001') and a natural-language relation trigger 'hybrid'?",
        ],
    )
    
    demo_rule_based_classification()
    demo_full_classification()
    demo_routing()
    demo_rerouting_analysis()
    demo_configuration()
    demo_testing()


if __name__ == "__main__":
    main()
