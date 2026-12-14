"""Lightweight RDF-style knowledge graph for incident intelligence."""

from .knowledge_graph import KnowledgeGraph, extract_entities_from_doc

__all__ = ["KnowledgeGraph", "extract_entities_from_doc"]
