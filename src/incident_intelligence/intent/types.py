"""
Intent Classification Types

This module defines the data structures used for intent classification.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any, List


class QueryIntent(str, Enum):
    """Categories of query intents for routing."""
    
    NATURAL_LANGUAGE = "natural_language"
    """Natural language query requiring vector search"""
    
    STRUCTURED = "structured"
    """Structured query with explicit entities that can use KG traversal"""
    
    HYBRID = "hybrid"
    """Mixed intent requiring both vector and KG approaches"""
    
    ROUTING = "routing"
    """Query specifically about routing or intent classification itself"""
    
    GENERAL = "general"
    """General knowledge question"""


@dataclass
class ClassifiedQuery:
    """Result of intent classification."""
    
    intent: QueryIntent
    confidence: float
    entities: List[str]
    extracted_parameters: Dict[str, Any]
    reasoning: str


@dataclass
class IntentClassifierConfig:
    """Configuration for the intent classifier."""
    
    jev_model: str = "jev/classifier-medium"
    temperature: float = 0.0
    max_retries: int = 2
    fallback_chain: bool = True


# Intent patterns for rule-based classification (used as fallback)
STRUCTURED_PATTERNS = {
    "incidents_caused_by_component": [
        r"(find\s+)?incidents\s+(caused\s+)?by\s+(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)",
        r"(show\s+)?incidents\s+related\s+to\s+(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)",
    ],
    "incidents_affecting_service": [
        r"(find\s+)?incidents\s+(affecting|affects)\s+(customer-api|order-processor|billing-engine|auth-token-service)",
        r"(show\s+)?incidents\s+for\s+(customer-api|order-processor|billing-engine|auth-token-service)",
    ],
    "runbooks_for_component": [
        r"(find\s+)?runbooks\s+(for|cover)\s+(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)",
        r"(show\s+)?runbooks\s+about\s+(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)",
    ],
    "policies_violated": [
        r"(find\s+)?policies\s+(violated|violates)\s+(INC-\d+)",
        r"(show\s+)?policies\s+(violated|violates)\s+(INC-\d+)",
    ],
    "incidents_similar_to": [
        r"(find\s+)?incidents\s+(similar|like)\s+(INC-\d+)",
        r"(show\s+)?incidents\s+similar\s+to\s+(INC-\d+)",
    ],
    "caused_by_and_violates": [
        r"(find\s+)?incidents\s+(caused\s+)?by\s+(\w+)\s+(and\s+)?violates?\s+(ADR|PRD)-\d+",
    ],
}

# Natural language patterns (fallback detection)
NATURAL_LANGUAGE_PATTERNS = [
    r"what\s+(is|are|was|were)\s+.*\?",
    r"how\s+.*\?",
    r"why\s+.*\?",
    r"tell\s+me\s+about",
    r"explain\s+.*\?",
]

# Entities that suggest structured intent
STRUCTURED_ENTITIES = [
    "INC-", "ADR-", "RB-", "PRD-",
    "HikariCP", "PostgreSQL", "Redis", "Kafka", "JVM", "Aurora",
    "customer-api", "order-processor", "billing-engine", "auth-token-service",
]
