"""
Intent Router

This module provides a router that routes classified queries to appropriate
retrieval methods (vector search, knowledge graph traversal, or hybrid).
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass

from incident_intelligence.intent.classifier import default_classifier, IntentClassifier
from incident_intelligence.intent.types import QueryIntent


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
    
    def __init__(self, classifier: IntentClassifier = None):
        self.classifier = classifier or default_classifier
    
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


# Create a singleton instance for convenience
default_router = IntentRouter()
