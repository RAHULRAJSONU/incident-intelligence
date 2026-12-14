"""
CONCEPT: Building a Knowledge Graph from RAG Documents
=======================================================
This tutorial shows how to extract structured facts from unstructured incident
documents and populate a knowledge graph for enhanced RAG.

PHASE 1: Parse documents and extract entities
PHASE 2: Identify relationships between entities
PHASE 3: Populate knowledge graph with RDF-style triples
PHASE 4: Use knowledge graph for query routing and answer synthesis

Run: uv run python learn/ontology/02_build_knowledge_graph.py
"""

import sys
import json
from pathlib import Path
from typing import TypedDict, List, Dict, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import print_primm_header


# ============================================================================
# PART 1: KNOWLEDGE GRAPH DATA STRUCTURES
# ============================================================================

class KnowledgeGraph:
    """Simple knowledge graph representation using triples."""
    
    def __init__(self):
        self.triples: List[tuple[str, str, str]] = []
        self.entities: Dict[str, dict] = {}
    
    def add_triple(self, subject: str, predicate: str, object_: str):
        """Add a triple (subject, predicate, object) to the graph."""
        self.triples.append((subject, predicate, object_))
    
    def add_entity(self, entity_id: str, entity_type: str, attributes: dict = None):
        """Register an entity with its type and attributes."""
        self.entities[entity_id] = {
            "id": entity_id,
            "type": entity_type,
            **(attributes or {})
        }
    
    def get_objects(self, subject: str, predicate: str) -> List[str]:
        """Get all objects for a given subject and predicate."""
        return [obj for sub, pred, obj in self.triples if sub == subject and pred == predicate]
    
    def get_subjects(self, predicate: str, object_: str) -> List[str]:
        """Get all subjects for a given predicate and object."""
        return [sub for sub, pred, obj in self.triples if pred == predicate and obj == object_]
    
    def get_triples_by_subject(self, subject: str) -> List[tuple]:
        """Get all triples with a given subject."""
        return [(s, p, o) for s, p, o in self.triples if s == subject]


# ============================================================================
# PART 2: ENTITY EXTRACTION
# ============================================================================

def extract_entities_from_document(doc: dict) -> Dict[str, dict]:
    """Extract entities from a single document."""
    entities = {}
    
    doc_id = doc["id"]
    doc_type = doc["document_type"]
    
    # Extract main entity (the document itself)
    entity_id = doc_id
    entity_type = {
        "postmortem": "Incident",
        "runbook": "Runbook",
        "adr": "ADR",
        "prd": "PRD",
    }.get(doc_type, "Document")
    
    entities[entity_id] = {
        "id": doc_id,
        "type": entity_type,
        "title": doc.get("title", ""),
        "document_type": doc_type,
        "created_at": doc.get("created_at", ""),
        "status": doc.get("status", ""),
        "author": doc.get("author", ""),
        "tags": doc.get("tags", []),
        "service": doc.get("service", ""),
        "severity": doc.get("severity", ""),
    }
    
    # Extract related entities from content
    content = doc.get("content", "")
    
    # Extract incident IDs (INC-10xx)
    import re
    incident_refs = re.findall(r'\b(INC-\d+)\b', content)
    for inc_id in incident_refs:
        if inc_id not in entities:
            entities[inc_id] = {
                "id": inc_id,
                "type": "Incident",
            }
    
    # Extract runbook IDs (RB-2xxx)
    runbook_refs = re.findall(r'\b(RB-\d+)\b', content)
    for rb_id in runbook_refs:
        if rb_id not in entities:
            entities[rb_id] = {
                "id": rb_id,
                "type": "Runbook",
            }
    
    # Extract ADR IDs (ADR-3xxx)
    adr_refs = re.findall(r'\b(ADR-\d+)\b', content)
    for adr_id in adr_refs:
        if adr_id not in entities:
            entities[adr_id] = {
                "id": adr_id,
                "type": "ADR",
            }
    
    # Extract PRD IDs (PRD-4xxx)
    prd_refs = re.findall(r'\b(PRD-\d+)\b', content)
    for prd_id in prd_refs:
        if prd_id not in entities:
            entities[prd_id] = {
                "id": prd_id,
                "type": "PRD",
            }
    
    # Extract component names from content
    component_keywords = ["HikariCP", "PostgreSQL", "Redis", "Kafka", "JVM", "Aurora", 
                         "Resilience4j", "OpenTelemetry", "Kubernetes", "JWKS", "OAuth2"]
    for kw in component_keywords:
        if kw.lower() in content.lower():
            comp_id = kw.replace("-", "").replace(" ", "")
            if comp_id not in entities:
                entities[comp_id] = {
                    "id": comp_id,
                    "type": "Component",
                    "category": "library",
                }
    
    # Extract service names from tags
    for tag in doc.get("tags", []):
        if tag in ["customer-api", "order-processor", "catalog-cache-service", 
                  "billing-engine", "auth-token-service", "edge-gateway", 
                  "telemetry-collector", "notification-dispatcher"]:
            if tag not in entities:
                entities[tag] = {
                    "id": tag,
                    "type": "Service",
                    "team": "unknown",
                }
    
    return entities


# ============================================================================
# PART 3: RELATIONSHIP EXTRACTION
# ============================================================================

def extract_relationships(doc: dict, kg: KnowledgeGraph, entities: Dict[str, dict]):
    """Extract relationships between entities from a document."""
    doc_id = doc["id"]
    doc_type = doc["document_type"]
    content = doc.get("content", "")
    tags = doc.get("tags", [])
    
    # Determine relationship types based on document type
    if doc_type == "postmortem":
        # Extract root cause relationships (causedBy)
        if "HikariCP" in content:
            kg.add_triple(doc_id, "causedBy", "HikariCP")
        if "PostgreSQL" in content or "aurora-pg" in content:
            kg.add_triple(doc_id, "causedBy", "PostgreSQL")
        if "Redis" in content:
            kg.add_triple(doc_id, "causedBy", "Redis")
        if "Kafka" in content:
            kg.add_triple(doc_id, "causedBy", "Kafka")
        
        # Extract affected services
        service = doc.get("service")
        if service:
            kg.add_triple(doc_id, "affects", service)
        
        # Extract violated policies (ADRs and PRDs referenced)
        adr_refs = re.findall(r'\b(ADR-\d+)\b', content)
        for adr_id in adr_refs:
            kg.add_triple(doc_id, "violates", adr_id)
        
        # Extract mitigating runbooks
        runbook_refs = re.findall(r'\b(RB-\d+)\b', content)
        for rb_id in runbook_refs:
            kg.add_triple(doc_id, "mitigatedBy", rb_id)
        
        # Extract referenced policies
        prd_refs = re.findall(r'\b(PRD-\d+)\b', content)
        for prd_id in prd_refs:
            kg.add_triple(doc_id, "referencedIn", prd_id)
    
    elif doc_type == "runbook":
        # Extract covered components/services
        if "HikariCP" in content or "connection-pool" in tags:
            kg.add_triple(doc_id, "covers", "HikariCP")
        if "PostgreSQL" in content or "postgresql" in tags:
            kg.add_triple(doc_id, "covers", "PostgreSQL")
        if "Redis" in content or "cache-stampede" in tags:
            kg.add_triple(doc_id, "covers", "Redis")
        if "Kafka" in content or "kafka" in tags:
            kg.add_triple(doc_id, "covers", "Kafka")
        if "JVM" in content or "java" in content:
            kg.add_triple(doc_id, "covers", "JVM")
        
        # Extract governed services
        service = doc.get("service")
        if service:
            kg.add_triple(doc_id, "covers", service)
        
        # Extract addressed incidents
        incident_refs = re.findall(r'\b(INC-\d+)\b', content)
        for inc_id in incident_refs:
            kg.add_triple(doc_id, "addresses", inc_id)
    
    elif doc_type == "adr":
        # Extract governed services/components
        service = doc.get("service")
        if service:
            kg.add_triple(doc_id, "governs", service)
        
        # Extract addressed incidents
        incident_refs = re.findall(r'\b(INC-\d+)\b', content)
        for inc_id in incident_refs:
            kg.add_triple(doc_id, "addresses", inc_id)
        
        # Extract implemented in runbooks
        runbook_refs = re.findall(r'\b(RB-\d+)\b', content)
        for rb_id in runbook_refs:
            kg.add_triple(doc_id, "implementedIn", rb_id)
    
    elif doc_type == "prd":
        # Extract governed services
        service = doc.get("service")
        if service:
            kg.add_triple(doc_id, "governs", service)
        
        # Extract addressed incidents
        incident_refs = re.findall(r'\b(INC-\d+)\b', content)
        for inc_id in incident_refs:
            kg.add_triple(doc_id, "addresses", inc_id)
        
        # Extract referenced runbooks
        runbook_refs = re.findall(r'\b(RB-\d+)\b', content)
        for rb_id in runbook_refs:
            kg.add_triple(doc_id, "references", rb_id)


# ============================================================================
# PART 4: BUILD KNOWLEDGE GRAPH FROM DATASET
# ============================================================================

import re


def build_knowledge_graph_from_dataset(data_dir: Path = None) -> KnowledgeGraph:
    """Build a knowledge graph from the incident intelligence dataset."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parents[2] / "src" / "incident_intelligence" / "data" / "raw"
    
    documents_path = data_dir / "documents.json"
    
    if not documents_path.exists():
        raise FileNotFoundError(f"Documents not found at {documents_path}")
    
    with open(documents_path, "r", encoding="utf-8") as f:
        documents = json.load(f)
    
    kg = KnowledgeGraph()
    
    # Phase 1: Extract all entities
    print(f"Processing {len(documents)} documents...")
    all_entities = {}
    
    for doc in documents:
        entities = extract_entities_from_document(doc)
        all_entities.update(entities)
    
    # Phase 2: Register entities in graph
    for entity_id, entity_info in all_entities.items():
        kg.add_entity(entity_id, entity_info["type"], entity_info)
    
    # Phase 3: Extract relationships
    for doc in documents:
        extract_relationships(doc, kg, all_entities)
    
    print(f"Built knowledge graph with {len(kg.entities)} entities and {len(kg.triples)} triples")
    
    return kg


# ============================================================================
# PART 5: KNOWLEDGE GRAPH OPERATIONS
# ============================================================================

def find_incidents_by_component(kg: KnowledgeGraph, component: str) -> List[str]:
    """Find all incidents caused by a specific component."""
    return kg.get_subjects("causedBy", component)


def find_runbooks_for_incident(kg: KnowledgeGraph, incident_id: str) -> List[str]:
    """Find runbooks that mitigate a specific incident."""
    return kg.get_objects(incident_id, "mitigatedBy")


def find_related_incidents(kg: KnowledgeGraph, incident_id: str) -> set:
    """Find incidents related to a given incident via shared causes or effects."""
    related = set()
    
    # Get direct causes of this incident
    causes = kg.get_objects(incident_id, "causedBy")
    
    # Find other incidents with same causes
    for cause in causes:
        related.update(kg.get_subjects("causedBy", cause))
    
    # Get services affected by this incident
    affected_services = kg.get_objects(incident_id, "affects")
    
    # Find other incidents affecting same services
    for service in affected_services:
        related.update(kg.get_subjects("affects", service))
    
    # Remove the original incident
    related.discard(incident_id)
    
    return related


def get_incident_summary(kg: KnowledgeGraph, incident_id: str) -> dict:
    """Get a summary of facts about an incident."""
    summary = {
        "incident_id": incident_id,
        "entities": kg.entities.get(incident_id, {}),
        "caused_by": kg.get_objects(incident_id, "causedBy"),
        "affects": kg.get_objects(incident_id, "affects"),
        "violates": kg.get_objects(incident_id, "violates"),
        "mitigated_by": kg.get_objects(incident_id, "mitigatedBy"),
        "referenced_in": kg.get_subjects("referencedIn", incident_id),
    }
    return summary


# ============================================================================
# PART 6: USAGE EXAMPLES
# ============================================================================

def demo_knowledge_graph():
    """Demonstrate knowledge graph building and querying."""
    
    print("=" * 70)
    print("BUILDING KNOWLEDGE GRAPH FROM DATASET")
    print("=" * 70)
    
    try:
        kg = build_knowledge_graph_from_dataset()
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        print("Using sample knowledge graph for demonstration...")
        kg = build_sample_knowledge_graph()
    
    print("\n" + "=" * 70)
    print("KNOWLEDGE GRAPH STATISTICS")
    print("=" * 70)
    print(f"Entities: {len(kg.entities)}")
    print(f"Triples: {len(kg.triples)}")
    print(f"\nEntity types:")
    type_counts = {}
    for entity_id, entity_info in kg.entities.items():
        entity_type = entity_info.get("type", "Unknown")
        type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
    for entity_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {entity_type}: {count}")
    
    print("\n" + "=" * 70)
    print("SAMPLE QUERIES")
    print("=" * 70)
    
    # Query 1: Find incidents caused by HikariCP
    print("\n1. Incidents caused by HikariCP:")
    incidents = find_incidents_by_component(kg, "HikariCP")
    for inc in sorted(incidents):
        print(f"   - {inc}")
    
    # Query 2: Find runbooks for a specific incident
    if "INC-1001" in kg.entities:
        print("\n2. Runbooks for INC-1001:")
        runbooks = find_runbooks_for_incident(kg, "INC-1001")
        for rb in sorted(runbooks):
            print(f"   - {rb}")
    
    # Query 3: Find related incidents
    if "INC-1001" in kg.entities:
        print("\n3. Incidents related to INC-1001:")
        related = find_related_incidents(kg, "INC-1001")
        for inc in sorted(related):
            print(f"   - {inc}")
    
    # Query 4: Get incident summary
    if "INC-1001" in kg.entities:
        print("\n4. Summary for INC-1001:")
        summary = get_incident_summary(kg, "INC-1001")
        print(f"   Caused by: {summary['caused_by']}")
        print(f"   Affects: {summary['affects']}")
        print(f"   Violates: {summary['violates']}")
        print(f"   Mitigated by: {summary['mitigated_by']}")
    
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print("""
1. KNOWLEDGE GRAPH ENHANCES RAG BY:
   - Converting unstructured text into structured, queryable facts
   - Enabling relationship-based queries ("find incidents caused by X")
   - Supporting multi-hop reasoning ("find incidents caused by components covered by runbook Y")
   - Reducing hallucination by grounding answers in explicit relationships

2. HYBRID RAG APPROACH:
   - Use vector search for natural language questions
   - Use knowledge graph for structured queries and fact verification
   - Combine both: ask the LLM to generate KG queries from natural language

3. SCALABILITY:
   - For small datasets: store triples in memory (as shown)
   - For production: use a graph database (Neo4j, Amazon Neptune)
   - Index triples by predicate for efficient lookup

4. ONTOLOGY + KG IN PRODUCTION:
   - Define ontology schema (classes, properties, relationships)
   - Populate KG from documents using NLP/LLM extraction
   - Use KG for query rewriting and answer synthesis
   - Maintain KG updates alongside document changes
""")


def build_sample_knowledge_graph() -> KnowledgeGraph:
    """Build a small sample knowledge graph for demonstration."""
    kg = KnowledgeGraph()
    
    # Add entities
    kg.add_entity("INC-1001", "Incident", {
        "title": "Customer API latency spike and HikariCP exhaustion",
        "severity": "SEV-1",
    })
    kg.add_entity("INC-1002", "Incident", {
        "title": "Order processor Kafka consumer lag",
        "severity": "SEV-1",
    })
    kg.add_entity("RB-2001", "Runbook", {
        "title": "Diagnosing and Mitigating HikariCP Connection Pool Exhaustion",
    })
    kg.add_entity("RB-2002", "Runbook", {
        "title": "Resolving Kafka Consumer Lag and Rebalance Storms",
    })
    kg.add_entity("ADR-3002", "ADR", {
        "title": "Readiness probes MUST NOT include downstream DB health checks",
    })
    kg.add_entity("HikariCP", "Component", {"category": "connection_pool"})
    kg.add_entity("PostgreSQL", "Component", {"category": "database"})
    kg.add_entity("Kafka", "Component", {"category": "messaging"})
    kg.add_entity("customer-api", "Service", {"team": "platform-experience"})
    kg.add_entity("order-processor", "Service", {"team": "commerce"})
    
    # Add relationships
    kg.add_triple("INC-1001", "causedBy", "HikariCP")
    kg.add_triple("INC-1001", "causedBy", "PostgreSQL")
    kg.add_triple("INC-1001", "affects", "customer-api")
    kg.add_triple("INC-1001", "violates", "ADR-3002")
    kg.add_triple("INC-1001", "mitigatedBy", "RB-2001")
    
    kg.add_triple("INC-1002", "causedBy", "Kafka")
    kg.add_triple("INC-1002", "affects", "order-processor")
    kg.add_triple("INC-1002", "mitigatedBy", "RB-2002")
    
    kg.add_triple("RB-2001", "covers", "HikariCP")
    kg.add_triple("RB-2001", "covers", "PostgreSQL")
    kg.add_triple("RB-2002", "covers", "Kafka")
    
    kg.add_triple("ADR-3002", "governs", "customer-api")
    
    return kg


if __name__ == "__main__":
    print_primm_header(
        title="Ontology 02 — Building a Knowledge Graph from Incident Docs",
        subgoals=[
            "Extract typed entities (Incident, Runbook, ADR, Service, Component)",
            "Infer directed predicates (causedBy, affects, mitigatedBy, governs)",
            "Traverse triples in O(edges) for structured & multi-hop lookup",
        ],
        predict_questions=[
            "Why does find_root_cause_chain need 2-hop traversal instead of string similarity?",
            "How many documents/triples are extracted from src/incident_intelligence/data/raw/?",
        ],
    )
    demo_knowledge_graph()
