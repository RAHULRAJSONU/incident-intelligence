"""
Intent Classification Module

This module provides intent classification capabilities using the Jev model.
It supports routing queries to appropriate retrieval methods (vector search, 
knowledge graph traversal, or hybrid approach) for enhanced RAG.

Key classes:
    QueryIntent: Enum for classification categories
    IntentClassifier: Main classifier using Jev model
    IntentRouter: Routes queries based on classified intent
"""

from .classifier import IntentClassifier
from .router import IntentRouter
from .types import QueryIntent

__all__ = ["IntentClassifier", "IntentRouter", "QueryIntent"]
