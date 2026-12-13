"""
CONCEPT: Ontology Fundamentals for Incident Intelligence RAG
============================================================
An ontology is a formal specification of shared concepts and their relationships.
In RAG, ontologies help:

1. Disambiguate terms (e.g., "cache" could mean Redis, CDN, or CPU cache)
2. Capture relationships (e.g., "INC-1001 was caused by" -> "HikariCP exhaustion")
3. Enable semantic query expansion (find related concepts automatically)
4. Support reasoning (infer new facts from existing ones)

ONTLOGY COMPONENTS
==================
- Classes/Concepts: Categories of things (Incident, Service, Runbook, Protocol)
- Properties/Attributes: Characteristics of classes (severity, createdAt, affectedService)
- Relationships: How concepts connect (causedBy, violates, coveredBy)
- Individuals: Specific instances (INC-1001, customer-api, RB-2001)
- Axioms: Rules/constraints (all SEV-1 incidents must have a rootCause)

IMPLEMENTATION APPROACH
=======================
This tutorial uses the Web Ontology Language (OWL) and RDF vocabulary
to define an incident intelligence ontology.

Run: uv run python learn/ontology/01_ontology_basics.py
"""

# ============================================================================
# PART 1: ONTOLOGY DESIGN PRINCIPLES
# ============================================================================

ONTOLOGY_DESIGN_GUIDELINES = """
Ontology Design Principles for TechnicalIncident Intelligence:

1. Open World Assumption
   - The knowledge base is incomplete by default
   - Absence of a fact doesn't mean it's false
   - Supports incremental knowledge addition

2. Unique Name Assumption
   - Different names refer to different things
   - INC-1001 and INC-1002 are distinct incidents
   - Enables reliable linking across documents

3. Domain-Specific Taxonomy
   - Core concepts: Incident, Service, Component, Protocol, Metric
   - Relationships: causedBy, affects, mitigatedBy, referencedIn
   - Hierarchies: SEV-1 > SEV-2 (severity levels)

4. Granularity Trade-offs
   - Fine-grained: Separate classes for HikariCP, PostgreSQL, Redis
   - Coarse-grained: Generic "Component" class with type attribute
   - Recommendation: Start coarse, refine based on query patterns

5. Cardinality Constraints
   - An incident has exactly 1 rootCause
   - An incident can have multiple affectedServices
   - A runbook covers multiple incident types
"""

# ============================================================================
# PART 2: ONTOLOGY TERMINOLOGY
# ============================================================================

ONTology_TERMINOLOGY = """
Key Ontology Terms in RAG Context:

Entity/Class         | Example              | Description
---------------------|----------------------|----------------------------------
Incident             | INC-1001             | A specific incident report
Service              | customer-api         | A microservice
Component            | HikariCP             | A software component
Protocol             | Resilience4j         | A resilience pattern
Metric               | hikaricp_connections | A monitored metric
Runbook              | RB-2001              | An operational procedure
ADR                  | ADR-3002             | Architecture Decision Record
PRD                  | PRD-4001             | Product Requirement Document

Relationship         | Example                          | Description
---------------------|----------------------------------|----------------------------------
causedBy             | INC-1001 causedBy HikariCP       | Root cause relationship
affects              | INC-1001 affects customer-api    | Impact relationship
violates             | INC-1001 violates ADR-3002       | Policy violation
mitigatedBy          | INC-1001 mitigatedBy RB-2001     | Resolution relationship
referencedIn         | ADR-3002 referencedIn INC-1001   | Cross-reference
covers               | RB-2001 covers HikariCP          | Scope relationship
governs              | ADR-3002 governs customer-api    | Policy governance

Attribute            | Example                          | Type
---------------------|----------------------------------|------------------
severity             | INC-1001 hasSeverity SEV-1       | Enumeration
createdAt            | INC-1001 hasCreatedAt 2026-09-12 | DateTime
durationMinutes      | INC-1001 hasDuration 46          | Integer
status               | ADR-3002 hasStatus accepted      | Enumeration
author               | INC-1001 hasAuthor "Maya Lin"    | String
"""

# ============================================================================
# PART 3: SIMPLE ONTOLOGY DEFINITION (Python Dictionary Format)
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
    """Demonstrate ontology concepts and querying."""
    
    print("=" * 70)
    print("ONTOLOGY DESIGN PRINCIPLES")
    print("=" * 70)
    print(ONTOLOGY_DESIGN_GUIDELINES)
    
    print("\n" + "=" * 70)
    print("ONTology TERMINOLOGY")
    print("=" * 70)
    print(ONTology_TERMINOLOGY)
    
    print("\n" + "=" * 70)
    print("KNOWLEDGE GRAPH TRIPLES (Sample)")
    print("=" * 70)
    print(f"Total triples in knowledge graph: {len(INCIDENT_KNOWLEDGE_GRAPH)}")
    print("Sample triples:")
    for triple in INCIDENT_KNOWLEDGE_GRAPH[:5]:
        print(f"  {triple[0]:20s} {triple[1]:20s} {triple[2]}")
    
    print("\n" + "=" * 70)
    print("REASONING EXAMPLES")
    print("=" * 70)
    
    # Find incidents related to INC-1001
    print("\n1. Incidents related to INC-1001:")
    related = infer_related_incidents(INCIDENT_INTELLIGENCE_ONTOLOGY, "INC-1001")
    for inc in related:
        print(f"   - {inc} (shares cause, affected service, or violated policy)")
    
    # Find runbooks for HikariCP
    print("\n2. Runbooks covering HikariCP:")
    runbooks = find_runbooks_for_component(INCIDENT_INTELLIGENCE_ONTOLOGY, "HikariCP")
    for rb in runbooks:
        print(f"   - {rb}")
    
    # Find policies violated by INC-1001
    print("\n3. Policies violated by INC-1001:")
    policies = get_violated_policies(INCIDENT_INTELLIGENCE_ONTOLOGY, "INC-1001")
    for p in policies:
        print(f"   - {p}")
    
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print("""
1. ONTOLOGY ENRICHES RAG BY:
   - Structuring unstructured incident text into machine-readable facts
   - Enabling semantic query expansion (find related incidents automatically)
   - Supporting reasoning (infer new relationships from existing data)

2. RAG + ONTOLOGY HYBRID APPROACH:
   - Use vector search for natural language queries
   - Use ontology traversal for structured questions ("find incidents caused by X")
   - Combine both for hybrid queries ("incidents similar to INC-1001 that also violated ADR-3002")

3. ONTOLOGY EVOLUTION:
   - Start with a simple schema based on your document types
   - Expand based on query patterns and reasoning needs
   - Keep it lightweight; you don't need full OWL-DL for RAG

4. IMPLEMENTATION PATH:
   - Phase 1: Define core classes and relationships (done in this tutorial)
   - Phase 2: Populate knowledge graph from existing documents
   - Phase 3: Implement query routing (NL -> ontology traversal or vector search)
   - Phase 4: Add reasoning rules for advanced queries
""")


if __name__ == "__main__":
    demo_ontology_basics()
