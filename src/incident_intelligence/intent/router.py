"""
Intent Router

This module provides a router that routes classified queries to appropriate
retrieval methods (vector search, knowledge graph traversal, or hybrid).
"""

from typing import Any, Callable, Dict, Optional
from dataclasses import dataclass

from incident_intelligence.intent.classifier import default_classifier, IntentClassifier
from incident_intelligence.intent.types import QueryIntent
from incident_intelligence.ontology.knowledge_graph import KnowledgeGraph


@dataclass
class RoutingResult:
    """Result of routing a query."""
    
    retrieval_method: str  # "vector_search", "kg_traversal", "hybrid"
    intent: str
    confidence: float
    entities: list
    reasoning: str


class IntentRouter:
    """
    Routes queries to appropriate retrieval methods based on classified intent.
    
    Routing strategy:
    - structured → kg_traversal
    - natural_language → vector_search  
    - hybrid → hybrid (both methods)
    - general → vector_search (general knowledge)
    """
    
    def __init__(
        self,
        classifier: IntentClassifier = None,
        knowledge_graph: Optional[KnowledgeGraph] = None,
    ):
        self.classifier = classifier or default_classifier
        self._knowledge_graph = knowledge_graph

    @property
    def knowledge_graph(self) -> KnowledgeGraph:
        if self._knowledge_graph is None:
            self._knowledge_graph = KnowledgeGraph.from_default_dataset()
        return self._knowledge_graph
    
    def route(self, query: str) -> RoutingResult:
        """
        Classify and route a query to the appropriate retrieval method.
        
        Args:
            query: The user query string
            
        Returns:
            RoutingResult with retrieval method and classification details
        """
        classification = self.classifier.classify_with_confidence(query)
        
        intent = classification["intent"]
        confidence = classification["confidence"]
        entities = classification["entities"]
        reasoning = classification["reasoning"]
        
        # Route based on intent
        if intent == "structured":
            retrieval_method = "kg_traversal"
        elif intent == "natural_language":
            retrieval_method = "vector_search"
        elif intent == "hybrid":
            retrieval_method = "hybrid"
        elif intent == "general":
            retrieval_method = "vector_search"  # General knowledge from RAG
        else:
            # Default fallback
            retrieval_method = "vector_search"
            reasoning += " (default fallback to vector search)"
        
        return RoutingResult(
            retrieval_method=retrieval_method,
            intent=intent,
            confidence=confidence,
            entities=entities,
            reasoning=reasoning,
        )
    
    def route_with_options(self, query: str, options: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Route a query and return detailed routing information.
        
        Args:
            query: The user query string
            options: Additional routing options (e.g., available retrieval methods)
            
        Returns:
            Dict with routing details and options
        """
        routing_result = self.route(query)
        
        options = options or {}
        available_methods = options.get("available_methods", ["vector_search", "kg_traversal", "hybrid"])
        
        # Validate routing method is available
        if routing_result.retrieval_method not in available_methods:
            # Fall back to first available method
            fallback_method = available_methods[0] if available_methods else "vector_search"
            routing_result.retrieval_method = fallback_method
            routing_result.reasoning += f" (fallback to {fallback_method})"
        
        return {
            "query": query,
            "retrieval_method": routing_result.retrieval_method,
            "intent": routing_result.intent,
            "confidence": routing_result.confidence,
            "entities": routing_result.entities,
            "reasoning": routing_result.reasoning,
            "available_methods": available_methods,
        }

    def execute_route(
        self,
        query: str,
        vector_fn: Optional[Callable[[str, int], list[dict[str, Any]]]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Classify a query, select retrieval strategy, and execute KG / vector retrieval."""
        routing = self.route(query)
        method = routing.retrieval_method
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _append_unique(items: list[dict[str, Any]]) -> None:
            for item in items:
                doc_id = str(item.get("id") or item.get("doc_id") or len(results))
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    results.append(item)

        kg_hits: list[dict[str, Any]] = []
        vec_hits: list[dict[str, Any]] = []
        if method in ("kg_traversal", "hybrid"):
            kg_hits = self.knowledge_graph.traverse_query(
                query, entities=routing.entities, top_k=top_k
            )
        if method in ("vector_search", "hybrid") and vector_fn is not None:
            vec_hits = vector_fn(query, top_k)

        if method == "hybrid" and kg_hits and vec_hits:
            # Interleave KG and vector candidates so hybrid results represent both sources within top_k.
            for idx in range(max(len(kg_hits), len(vec_hits))):
                if idx < len(kg_hits):
                    _append_unique([kg_hits[idx]])
                if idx < len(vec_hits):
                    _append_unique([vec_hits[idx]])
        else:
            _append_unique(kg_hits)
            _append_unique(vec_hits)

        return {
            "query": query,
            "retrieval_method": method,
            "intent": routing.intent,
            "confidence": routing.confidence,
            "entities": routing.entities,
            "results": results[:top_k],
        }


# Create a singleton instance for convenience
default_router = IntentRouter()
