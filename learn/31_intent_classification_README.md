# 31 — Intent Classification & Hybrid Query Routing

Companion notes for [31_intent_classification.py](file:///C:/ws/incident-intelligence/learn/31_intent_classification.py).

## Query Intent Categories
| Intent | Examples | Target Method |
|---|---|---|
| `structured` | `"Find incidents caused by HikariCP"`, `"What runbooks cover PostgreSQL?"` | `kg_traversal` |
| `natural_language` | `"What caused the customer API latency spike?"` | `vector_search` |
| `hybrid` | `"Show me runbooks for INC-1001"`, `"incidents similar to INC-1001 that affected billing-engine"` | `hybrid` (vector + KG) |
| `general` | `"What is a connection pool?"`, `"How does Redis caching work?"` | `vector_search` |

## Hybrid RAG Execution Flow
1. `routing = default_router.route(query)` classifies intent, entities, and confidence.
2. Dispatch to `vector_search`, `kg_traversal`, or both (`hybrid`) based on `routing.retrieval_method`.
3. Fuse results (e.g., RRF) and pass grounded evidence to generation.

## Performance & Production Guidelines
- Cache deterministic intent classifications (`@lru_cache` or Redis) keyed by normalized query.
- Run zero-cost rule-based classification first; escalate only low-confidence (`< 0.7`) queries to LLM/model classifiers.
- Validate `available_methods` in `route_with_options(...)` for graceful degradation when the KG or vector index is unavailable.
