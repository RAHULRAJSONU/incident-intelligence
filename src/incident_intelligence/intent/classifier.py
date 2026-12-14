"""
Intent Classifier using Jev Model

This module implements an intent classifier that uses the Jev model
to classify queries into structured, natural language, or hybrid intents.
"""

import re
from typing import Tuple, Dict, Any, List, Optional
from dataclasses import dataclass

from incident_intelligence.config import get_settings


class IntentClassifier:
    """
    Classifies user queries into intent categories.
    
    Uses a tiered approach:
    1. Rule-based patterns (fast, zero cost)
    2. Jev model classification (accurate, API call required)
    3. Fallback heuristics (safe defaults)
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.settings = get_settings()
        self.api_key = self.settings.typesafe_api_key.get_secret_value()
        
        # Try to import jev client
        self.jev_client = None
        try:
            import jev
            self.jev_client = jev.Client(api_key=self.api_key)
        except ImportError:
            print("Warning: 'jev' package not installed. Using rule-based classification only.")
            print("Install with: pip install jev")
        
        # Intent patterns for rule-based classification
        self.structured_patterns = {
            "incidents_caused_by_component": re.compile(
                r"(find\s+)?incidents\s+(caused\s+)?by\s+(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)",
                re.IGNORECASE
            ),
            "incidents_affecting_service": re.compile(
                r"(find\s+)?incidents\s+(affecting|affects)\s+(customer-api|order-processor|billing-engine|auth-token-service)",
                re.IGNORECASE
            ),
            "runbooks_for_component": re.compile(
                r"(find\s+)?runbooks\s+(for|cover)\s+(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)",
                re.IGNORECASE
            ),
            "policies_violated": re.compile(
                r"(find\s+)?policies\s+(violated|violates)\s+(INC-\d+)",
                re.IGNORECASE
            ),
            "incidents_similar_to": re.compile(
                r"(find\s+)?incidents\s+(?:similar(?:\s+to)?|like)\s+(INC-\d+)",
                re.IGNORECASE
            ),
            "caused_by_and_violates": re.compile(
                r"(find\s+)?incidents\s+(caused\s+)?by\s+(\w+)\s+(and\s+)?violates?\s+(ADR|PRD)-\d+",
                re.IGNORECASE
            ),
        }
        
        # Entity patterns for structured query detection
        self.entity_patterns = re.compile(
            r"\b(INC-\d+|ADR-\d+|RB-\d+|PRD-\d+)\b",
            re.IGNORECASE
        )
        
        # Service/component patterns
        self.component_patterns = re.compile(
            r"\b(HikariCP|PostgreSQL|Redis|Kafka|JVM|Aurora)\b",
            re.IGNORECASE
        )
        self.service_patterns = re.compile(
            r"\b(customer-api|order-processor|billing-engine|auth-token-service)\b",
            re.IGNORECASE
        )
    
    def classify(self, query: str) -> Tuple[str, Dict[str, Any]]:
        """
        Classify a query into an intent category.
        
        Args:
            query: The user query string
            
        Returns:
            Tuple of (intent_type, metadata)
            - intent_type: "structured", "natural_language", "hybrid", or "general"
            - metadata: Dict with confidence, entities, and reasoning
        """
        # Rule-based classification first (fast, zero cost)
        rule_result = self._classify_with_rules(query)
        if rule_result:
            return rule_result
        
        # Try Jev model classification
        if self.jev_client:
            try:
                model_result = self._classify_with_jev(query)
                if model_result:
                    return model_result
            except Exception as e:
                print(f"Jev model classification failed: {e}")
        
        # Fallback heuristics
        return self._classify_with_fallback(query)
    
    def _classify_with_rules(self, query: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """
        Rule-based intent classification.
        Returns (intent, metadata) if patterns match, None otherwise.
        """
        query_lower = query.lower()
        
        # Check for structured entity patterns first
        has_entities = bool(self.entity_patterns.search(query))
        has_components = bool(self.component_patterns.search(query))
        has_services = bool(self.service_patterns.search(query))
        
        # Check structured intent patterns
        matched_pattern = None
        for pattern_name, pattern in self.structured_patterns.items():
            if pattern.search(query):
                matched_pattern = pattern_name
                break
        
        # Determine intent based on patterns
        if matched_pattern:
            # Extract matched entities
            entities = []
            if has_components:
                entities.extend(self.component_patterns.findall(query))
            if has_services:
                entities.extend(self.service_patterns.findall(query))
            if has_entities:
                entities.extend(self.entity_patterns.findall(query))
            
            return (
                "structured",
                {
                    "confidence": 0.95,
                    "entities": list(set(entities)),
                    "pattern": matched_pattern,
                    "reasoning": f"Matched structured pattern: {matched_pattern}"
                }
            )
        
        # Hybrid detection: has structured entities but phrased naturally
        if has_entities and not matched_pattern:
            return (
                "hybrid",
                {
                    "confidence": 0.75,
                    "entities": self.entity_patterns.findall(query),
                    "reasoning": "Contains structured entities with natural language phrasing"
                }
            )
        
        # General non-incident knowledge queries (no incident/service/component terms)
        incident_terms = (
            "incident", "outage", "latency", "spike", "error", "failure",
            "postmortem", "runbook", "sev-", "root cause", "pool",
        )
        # Check general knowledge only when not asking about an incident/service/component
        if not (has_entities or has_components or has_services) and not any(
            t in query_lower for t in ("incident", "outage", "latency", "spike", "postmortem", "runbook", "sev-", "root cause")
        ):
            if any(ind in query_lower for ind in ("what is ", "who is ", "how does ", "explain ", "what are ")):
                return (
                    "general",
                    {
                        "confidence": 0.9,
                        "entities": [],
                        "reasoning": "General knowledge question not specific to incidents",
                    },
                )

        # Natural language detection
        nl_patterns = [
            r"what\s+(?:caused|happened|is|are|was|were)\b",
            r"how\s+.*\?",
            r"why\s+.*\?",
            r"tell\s+me\s+about",
            r"explain\s+.*\?",
            r"show\s+me",
        ]
        for pattern in nl_patterns:
            if re.search(pattern, query_lower):
                return (
                    "natural_language",
                    {
                        "confidence": 0.85,
                        "entities": [],
                        "reasoning": "Matched natural language query pattern"
                    }
                )
        
        return None  # No rule matched
    
    def _classify_with_jev(self, query: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """
        Classify using Jev model.
        Falls back to rule-based if Jev is not available.
        """
        # Jev model classification prompt
        prompt = f"""Classify the intent of this query into one of these categories:
- structured: Contains explicit entity references (INC-xxx, ADR-xxx, RB-xxx, PRD-xxx, HikariCP, PostgreSQL, etc.) and asks for specific relationships
- natural_language:asks for information in natural, exploratory terms
- hybrid: Mix of natural language with some structured entities

Query: "{query}"

Respond with exactly one word: structured, natural_language, or hybrid."""

        try:
            # Use Jev client if available
            if self.jev_client:
                response = self.jev_client.chat.completions.create(
                    model=self.config.get("jev_model", "jev/classifier-medium"),
                    messages=[
                        {"role": "system", "content": "You are an intent classifier. Respond with exactly one word."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=10,
                )
                intent = response.choices[0].message.content.strip().lower()
                
                # Validate response
                valid_intents = ["structured", "natural_language", "hybrid"]
                if intent in valid_intents:
                    # Extract entities for metadata
                    entities = self.entity_patterns.findall(query)
                    if not entities:
                        entities.extend(self.component_patterns.findall(query))
                    if not entities:
                        entities.extend(self.service_patterns.findall(query))
                    
                    return (
                        intent,
                        {
                            "confidence": 0.9,
                            "entities": list(set(entities)),
                            "reasoning": "Jev model classification",
                            "model_used": "jev/classifier-medium"
                        }
                    )
            
            # Fallback if Jev not available
            return None
            
        except Exception as e:
            print(f"Jev model classification failed: {e}")
            return None
    
    def _classify_with_fallback(self, query: str) -> Tuple[str, Dict[str, Any]]:
        """
        Fallback classification using heuristics.
        """
        query_lower = query.lower()
        
        # General queries (not incident-specific)
        general_indicators = [
            "hello", "hi ", "help", "what is", "who is", "how does",
            "tell me about", "explain", "what are"
        ]
        if any(indicator in query_lower for indicator in general_indicators):
            return (
                "general",
                {
                    "confidence": 0.9,
                    "entities": [],
                    "reasoning": "General knowledge question not specific to incidents"
                }
            )
        
        # Default to natural language for open-ended queries
        return (
            "natural_language",
            {
                "confidence": 0.5,
                "entities": [],
                "reasoning": "No clear pattern matched; defaulting to natural language"
            }
        )
    
    def classify_with_confidence(self, query: str) -> Dict[str, Any]:
        """
        Full classification with detailed confidence breakdown.
        
        Returns a dict with:
        - intent: str
        - confidence: float (overall)
        - confidence_breakdown: dict of method -> confidence
        - entities: list
        - reasoning: str
        """
        # Rule-based classification
        rule_match = self._classify_with_rules(query)
        rule_intent, rule_meta = rule_match if rule_match else ("", {})
        
        # Jev classification (if available)
        jev_match = self._classify_with_jev(query)
        jev_intent, jev_meta = jev_match if jev_match else ("", {})
        
        # Fallback
        fallback_intent, fallback_meta = self._classify_with_fallback(query)
        
        # Combine results with weighted confidence:
        # Rule-based matches (structured=0.95, natural_language=0.85, hybrid=0.75)
        # take precedence unless absent, then Jev model, then fallback.
        if rule_match:
            return {
                "intent": rule_intent,
                "confidence": rule_meta.get("confidence", 0.9),
                "confidence_breakdown": {"rules": rule_meta.get("confidence", 0.9)},
                "entities": rule_meta.get("entities", []),
                "reasoning": rule_meta.get("reasoning", ""),
                "method": "rules",
            }
        
        if jev_match and jev_meta.get("confidence", 0) >= 0.8:
            return {
                "intent": jev_intent,
                "confidence": jev_meta.get("confidence", 0.9),
                "confidence_breakdown": {"jev_model": jev_meta.get("confidence", 0.9)},
                "entities": jev_meta.get("entities", []),
                "reasoning": jev_meta.get("reasoning", ""),
                "method": "jev_model",
            }
        
        return {
            "intent": fallback_intent,
            "confidence": fallback_meta.get("confidence", 0.5),
            "confidence_breakdown": {"fallback": fallback_meta.get("confidence", 0.5)},
            "entities": fallback_meta.get("entities", []),
            "reasoning": fallback_meta.get("reasoning", ""),
            "method": "fallback",
        }


# Create a singleton instance for convenience
default_classifier = IntentClassifier()
