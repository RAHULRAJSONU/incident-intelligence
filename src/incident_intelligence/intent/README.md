# Intent Classification Module

This module provides intent classification capabilities for hybrid RAG systems in the Incident Intelligence project.

## Overview

Intent classification enables intelligent query routing by categorizing user queries into different intent types and directing them to the appropriate retrieval methods:

- **structured**: Explicit entity references (INC-xxx, ADR-xxx, etc.) → KG traversal
- **natural_language**: Open-ended questions → Vector search
- **hybrid**: Mix of natural language and structured entities → Both methods
- **general**: General knowledge questions → General RAG

## Architecture

```
User Query
    ↓
IntentClassifier
    ├─ Rule-based patterns (fast, zero cost)
    ├─ Jev model classification (accurate, API call)
    └─ Fallback heuristics (safe defaults)
    ↓
IntentRouter
    ├─ structured → kg_traversal
    ├─ natural_language → vector_search
    ├─ hybrid → hybrid (both)
    └─ general → vector_search
```

## Usage

### Basic Classification

```python
from incident_intelligence.intent.classifier import default_classifier

# Classify a query
query = "Find incidents caused by HikariCP"
intent, metadata = default_classifier.classify(query)
# Returns: ("structured", {"confidence": 0.95, "entities": ["HikariCP"], ...})
```

### Full Classification with Confidence

```python
from incident_intelligence.intent.classifier import default_classifier

classification = default_classifier.classify_with_confidence(query)
print(classification["intent"])  # "structured"
print(classification["confidence"])  # 0.95
print(classification["entities"])  # ["HikariCP"]
```

### Query Routing

```python
from incident_intelligence.intent.router import default_router

routing = default_router.route(query)
print(routing.retrieval_method)  # "kg_traversal"
print(routing.intent)  # "structured"
print(routing.confidence)  # 0.95
```

### Integration with Hybrid RAG

```python
from incident_intelligence.intent.router import default_router
from incident_intelligence.retrieval.vector_search import vector_search
from incident_intelligence.retrieval.kg_traversal import kg_traversal

def hybrid_rag_query(query: str):
    # Step 1: Classify and route
    routing = default_router.route(query)
    
    # Step 2: Execute appropriate retrieval
    if routing.retrieval_method == "kg_traversal":
        results = kg_traversal(query, entities=routing.entities)
    elif routing.retrieval_method == "vector_search":
        results = vector_search(query)
    elif routing.retrieval_method == "hybrid":
        # Run both methods in parallel
        vector_results = vector_search(query)
        kg_results = kg_traversal(query, entities=routing.entities)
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
```

## Configuration

### Custom Classifier

```python
from incident_intelligence.intent.classifier import IntentClassifier

classifier = IntentClassifier(config={
    "jev_model": "jev/classifier-small",  # Faster, cheaper
    "temperature": 0.1,
    "max_retries": 3,
    "fallback_chain": True,
})
```

## Performance Optimization

### Caching

```python
from functools import lru_cache
from incident_intelligence.intent.router import default_router

@lru_cache(maxsize=1000)
def cached_route(query: str):
    return default_router.route(query)

def route_query(query: str):
    result = cached_route(query)
    # Log uncertain classifications
    if result.confidence < 0.7:
        log_ambiguous_query(query, result)
    return result
```

### Batch Classification

```python
from concurrent.futures import ThreadPoolExecutor

queries = ["query1", "query2", "query3"]

def classify_query(query):
    return default_router.route(query)

with ThreadPoolExecutor() as executor:
    results = list(executor.map(classify_query, queries))
```

## Testing

Run the tutorial to see intent classification in action:

```bash
uv run python learn/31_intent_classification.py
```

## Files

- `__init__.py`: Module exports
- `types.py`: Data structures and type definitions
- `classifier.py`: IntentClassifier class with rule-based and Jev model classification
- `router.py`: IntentRouter class for query routing
- `README.md`: This file

## Tutorial

See `learn/31_intent_classification.py` for comprehensive examples including:
- Rule-based classification
- Jev model classification
- Query routing
- Rerouting analysis
- Configuration examples
- Integration with hybrid RAG
- Performance optimization strategies
- Testing and validation

## Production Considerations

1. **Cache Results**: Intent classification is deterministic per query
2. **Monitor Confidence**: Log queries with low confidence for review
3. **Fallback Chains**: Graceful degradation when Jev model is unavailable
4. **Metrics**: Track classification latency, intent distribution, and API error rates
5. **Test Coverage**: Ensure coverage for each intent category and edge cases

## Dependencies

- `pydantic`: Data validation
- `langchain-groq`: Groq integration (for LLM fallback)
- `jev`: Optional - for Jev model classification

Install Jev with: `pip install jev`

## Configuration

Add `TYPESAFE_API_KEY` to your `.env` file:

```env
TYPESAFE_API_KEY=your_api_key_here
```

## Related Documentation

- Tutorial: `learn/31_intent_classification.py`
- Ontology RAG: `learn/ontology/README.md`
- RAG Architectures: `learn/tutorial_index.md` (Section 5)
