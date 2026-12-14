"""
CONCEPT: Ontology Fundamentals for Incident Intelligence RAG
============================================================
Companion conceptual notes: learn/ontology/01_ontology_basics_README.md

Run: uv run python learn/ontology/01_ontology_basics.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import print_primm_header

# Concept notes live in learn/ontology/01_ontology_basics_README.md
# ============================================================================
# PART 1: SIMPLE ONTOLOGY DEFINITION (Python Dictionary Format)
# ============================================================================

# This is a lightweight ontology representation using Python dictionaries
# In production, you'd use an RDF/OWL library like rdflib or pyshacl

INCIDENT_INTELLIGENCE_ONTOLOGY = {
    "name": "IncidentIntelligenceOntology",
    "version": "1.0.0",
    "prefixes": {
        "ii": "https://example.invalid/ontology/incident-intelligence#",
        "ex": "https://example.invalid/data/",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "owl": "http://www.w3.org/2002/07/owl#",
        "xsd": "http://www.w3.org/2001/XMLSchema#",
    },
    "classes": {
        "Incident": {
            "description": "A reported incident or outage",
            "subClassOf": ["Event"],
            "attributes": [
                {"name": "severity", "type": "string", "values": ["SEV-1", "SEV-2", "SEV-3"]},
                {"name": "status", "type": "string", "values": ["investigating", "resolved", "approved"]},
                {"name": "createdAt", "type": "dateTime"},
                {"name": "durationMinutes", "type": "integer"},
                {"name": "author", "type": "string"},
            ],
        },
        "Service": {
            "description": "A microservice in the platform",
            "attributes": [
                {"name": "name", "type": "string", "unique": True},
                {"name": "team", "type": "string"},
                {"name": "technologyStack", "type": "array"},
            ],
        },
        "Component": {
            "description": "A software component or library",
            "attributes": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "category", "type": "string", "values": ["database", "messaging", "cache", "service_mesh"]},
            ],
        },
        "Runbook": {
            "description": "An operational procedure for incident response",
            "attributes": [
                {"name": "procedureId", "type": "string", "unique": True},
                {"name": "author", "type": "string"},
                {"name": "lastUpdated", "type": "dateTime"},
            ],
        },
        "ADR": {
            "description": "Architecture Decision Record",
            "attributes": [
                {"name": "decisionId", "type": "string", "unique": True},
                {"name": "status", "type": "string", "values": ["proposed", "accepted", "deprecated"]},
                {"name": "context", "type": "string"},
                {"name": "decision", "type": "string"},
            ],
        },
        "PRD": {
            "description": "Product Requirement Document",
            "attributes": [
                {"name": "requirementId", "type": "string", "unique": True},
                {"name": "status", "type": "string", "values": ["draft", "approved", "implemented"]},
                {"name": "priority", "type": "integer"},
            ],
        },
        "Protocol": {
            "description": "A resilience or observability protocol/pattern",
            "attributes": [
                {"name": "name", "type": "string", "unique": True},
                {"name": "category", "type": "string", "values": ["retry", "circuit_breaker", "rate_limiting", "bulkhead"]},
                {"name": "parameters", "type": "object"},
            ],
        },
        "Metric": {
            "description": "A monitored system metric",
            "attributes": [
                {"name": "name", "type": "string", "unique": True},
                {"name": "type", "type": "string", "values": ["counter", "gauge", "histogram", "summary"]},
                {"name": "unit", "type": "string"},
            ],
        },
        "Event": {
            "description": "A generic event in the system",
            "attributes": [
                {"name": "timestamp", "type": "dateTime"},
                {"name": "source", "type": "string"},
            ],
        },
    },
    "relationships": {
        "causedBy": {
            "domain": "Incident",
            "range": ["Component", "Service", "Protocol"],
            "description": "The incident was caused by this entity",
            "inverse": "causes",
        },
        "affects": {
            "domain": "Incident",
            "range": ["Service"],
            "description": "This incident impacted the specified service",
            "inverse": "wasAffectedBy",
        },
        "violates": {
            "domain": "Incident",
            "range": ["ADR", "PRD"],
            "description": "The incident violated this policy or requirement",
            "inverse": "wasViolatedBy",
        },
        "mitigatedBy": {
            "domain": "Incident",
            "range": ["Runbook"],
            "description": "This runbook was used to mitigate the incident",
            "inverse": "mitigates",
        },
        "referencedIn": {
            "domain": ["ADR", "PRD", "Runbook"],
            "range": "Incident",
            "description": "This document/reference was cited in the incident",
            "inverse": "references",
        },
        "covers": {
            "domain": "Runbook",
            "range": ["Component", "Service", "Protocol"],
            "description": "This runbook covers operations for this entity",
            "inverse": "isCoveredBy",
        },
        "governs": {
            "domain": ["ADR", "PRD"],
            "range": ["Service", "Component"],
            "description": "This decision or requirement governs this entity",
            "inverse": "isGovernedBy",
        },
        "uses": {
            "domain": ["Service", "Component"],
            "range": ["Protocol", "Component"],
            "description": "This entity uses the specified protocol or component",
            "inverse": "isUsedBy",
        },
        "monitors": {
            "domain": "Service",
            "range": "Metric",
            "description": "This service exposes the specified metric",
            "inverse": "isMonitoredFor",
        },
    },
    "axioms": [
        {
            "name": "UniqueIncidentId",
            "type": "functional",
            "for": "Incident.id",
            "description": "Each incident has exactly one unique identifier",
        },
        {
            "name": "SEV1HasDuration",
            "type": "constraint",
            "condition": "Incident.severity = 'SEV-1'",
            "requirement": "Incident.durationMinutes IS NOT NULL",
            "description": "SEV-1 incidents must have recorded duration",
        },
        {
            "name": "RootCauseIsComponent",
            "type": "constraint",
            "for": "causedBy",
            "description": "All causedBy relationships must point to Component, Service, or Protocol",
        },
        {
            "name": "NoSelfReference",
            "type": "constraint",
            "for": ["violates", "referencedIn", "governs"],
            "description": "Documents cannot reference themselves",
        },
    ],
}

# ============================================================================
# PART 4: KNOWLEDGE GRAPH REPRESENTATION
# ============================================================================

# Representing actual incident data as RDF triples
# Format: (subject, predicate, object)

INCIDENT_KNOWLEDGE_GRAPH = [
    # INC-1001 facts
    ("ex:INC-1001", "rdf:type", "ii:Incident"),
    ("ex:INC-1001", "ii:hasId", "INC-1001"),
    ("ex:INC-1001", "ii:hasSeverity", "SEV-1"),
    ("ex:INC-1001", "ii:hasStatus", "approved"),
    ("ex:INC-1001", "ii:hasCreatedAt", "2026-09-12T14:18:00Z"),
    ("ex:INC-1001", "ii:hasDuration", "46"),
    ("ex:INC-1001", "ii:hasAuthor", "Maya Lin"),
    
    # INC-1001 causedBy components
    ("ex:INC-1001", "ii:causedBy", "ex:aurora-pg"),
    ("ex:INC-1001", "ii:causedBy", "ex:HikariCP"),
    
    # INC-1001 affects services
    ("ex:INC-1001", "ii:affects", "ex:customer-api"),
    
    # INC-1001 violates policies
    ("ex:INC-1001", "ii:violates", "ex:ADR-3002"),
    
    # INC-1001 mitigated by runbook
    ("ex:INC-1001", "ii:mitigatedBy", "ex:RB-2001"),

    # INC-1004 facts (shares customer-api & HikariCP to demonstrate relationship inference)
    ("ex:INC-1004", "rdf:type", "ii:Incident"),
    ("ex:INC-1004", "ii:hasId", "INC-1004"),
    ("ex:INC-1004", "ii:hasSeverity", "SEV-2"),
    ("ex:INC-1004", "ii:causedBy", "ex:HikariCP"),
    ("ex:INC-1004", "ii:affects", "ex:customer-api"),
    ("ex:INC-1004", "ii:mitigatedBy", "ex:RB-2001"),
    
    # ADR-3002 facts
    ("ex:ADR-3002", "rdf:type", "ii:ADR"),
    ("ex:ADR-3002", "ii:hasDecisionId", "ADR-3002"),
    ("ex:ADR-3002", "ii:hasStatus", "accepted"),
    
    # ADR-3002 governs service
    ("ex:ADR-3002", "ii:governs", "ex:customer-api"),
    
    # RB-2001 facts
    ("ex:RB-2001", "rdf:type", "ii:Runbook"),
    ("ex:RB-2001", "ii:hasProcedureId", "RB-2001"),
    
    # RB-2001 covers component
    ("ex:RB-2001", "ii:covers", "ex:HikariCP"),
    
    # Components
    ("ex:HikariCP", "rdf:type", "ii:Component"),
    ("ex:HikariCP", "ii:hasName", "HikariCP"),
    ("ex:HikariCP", "ii:hasCategory", "connection_pool"),
    
    ("ex:aurora-pg", "rdf:type", "ii:Component"),
    ("ex:aurora-pg", "ii:hasName", "aurora-pg"),
    ("ex:aurora-pg", "ii:hasCategory", "database"),
    
    # Services
    ("ex:customer-api", "rdf:type", "ii:Service"),
    ("ex:customer-api", "ii:hasName", "customer-api"),
    ("ex:customer-api", "ii:hasTeam", "platform-experience"),
]

# ============================================================================
# PART 5: QUERYING THE ONTOLOGY
# ============================================================================

def infer_related_incidents(ontology: dict, incident_id: str) -> list[str]:
    """
    Given an incident ID, find related incidents through shared causes,
    affected services, or violated policies.
    
    This is a simple reasoning function that traverses the knowledge graph.
    """
    related = set()
    
    for subject, predicate, object_ in INCIDENT_KNOWLEDGE_GRAPH:
        if subject == f"ex:{incident_id}":
            # If incident X causedBy Component C, find other incidents caused by C
            if predicate == "ii:causedBy":
                for s2, p2, o2 in INCIDENT_KNOWLEDGE_GRAPH:
                    if o2 == object_ and s2 != subject and s2.startswith("ex:INC-"):
                        related.add(s2.replace("ex:", ""))
            
            # If incident X affects Service S, find other incidents affecting S
            if predicate == "ii:affects":
                for s2, p2, o2 in INCIDENT_KNOWLEDGE_GRAPH:
                    if o2 == object_ and s2 != subject and s2.startswith("ex:INC-"):
                        related.add(s2.replace("ex:", ""))
            
            # If incident X violates Policy P, find other incidents violating P
            if predicate == "ii:violates":
                for s2, p2, o2 in INCIDENT_KNOWLEDGE_GRAPH:
                    if o2 == object_ and s2 != subject and s2.startswith("ex:INC-"):
                        related.add(s2.replace("ex:", ""))
    
    return sorted(list(related))


def find_runbooks_for_component(ontology: dict, component_id: str) -> list[str]:
    """
    Given a component ID, find all runbooks that cover operations for it.
    """
    runbooks = []
    
    for subject, predicate, object_ in INCIDENT_KNOWLEDGE_GRAPH:
        if object_ == f"ex:{component_id}" and predicate == "ii:covers":
            if subject.startswith("ex:RB-"):
                runbooks.append(subject.replace("ex:", ""))
    
    return sorted(runbooks)


def get_violated_policies(ontology: dict, incident_id: str) -> list[str]:
    """
    Get all policies/requirements violated by an incident.
    """
    policies = []
    
    for subject, predicate, object_ in INCIDENT_KNOWLEDGE_GRAPH:
        if subject == f"ex:{incident_id}" and predicate == "ii:violates":
            policies.append(object_.replace("ex:", ""))
    
    return sorted(policies)


# ============================================================================
# PART 6: USAGE EXAMPLES
# ============================================================================

def demo_ontology_basics():
    """Demonstrate ontology schema inspection, triples, and reasoning."""
    print(
        f"Schema classes ({len(INCIDENT_INTELLIGENCE_ONTOLOGY['classes'])}):",
        ", ".join(INCIDENT_INTELLIGENCE_ONTOLOGY["classes"].keys()),
    )
    print(f"Total triples in knowledge graph: {len(INCIDENT_KNOWLEDGE_GRAPH)}")
    print("Sample triples:")
    for triple in INCIDENT_KNOWLEDGE_GRAPH[:5]:
        print(f"  {triple[0]:20s} {triple[1]:20s} {triple[2]}")

    print("\nReasoning examples:")
    related = infer_related_incidents(INCIDENT_INTELLIGENCE_ONTOLOGY, "INC-1001")
    print("  1. Incidents related to INC-1001:", related)
    runbooks = find_runbooks_for_component(INCIDENT_INTELLIGENCE_ONTOLOGY, "HikariCP")
    print("  2. Runbooks covering HikariCP:", runbooks)
    policies = get_violated_policies(INCIDENT_INTELLIGENCE_ONTOLOGY, "INC-1001")
    print("  3. Policies violated by INC-1001:", policies)
    print("\nSee learn/ontology/01_ontology_basics_README.md for concept reference.")


if __name__ == "__main__":
    print_primm_header(
        title="Ontology 01 — Schema, Triples & Reasoning",
        subgoals=[
            "Define entity classes, properties, and ontology relationships",
            "Represent facts as (subject, predicate, object) RDF triples",
            "Infer related incidents and applicable runbooks via shared components",
        ],
        predict_questions=[
            "Why can infer_related_incidents('INC-1001') link INC-1004 even without a direct INC-to-INC edge?",
            "What distinguishes the Open World Assumption from strict relational DB schemas?",
        ],
    )
    demo_ontology_basics()
