"""
In-memory Knowledge Graph constructed from incident intelligence raw documents.

Provides entity extraction, typed triple indexing, and multi-hop traversal for
structured and hybrid RAG queries routed by IntentRouter.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_DEFAULT_DOCUMENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "documents.json"

_COMPONENT_KEYWORDS = (
    "HikariCP",
    "PostgreSQL",
    "Redis",
    "Kafka",
    "Resilience4j",
    "Kubernetes",
    "OpenTelemetry",
    "JWKS",
    "OAuth2",
    "JVM",
    "Aurora",
)

_KNOWN_SERVICES = (
    "customer-api",
    "order-processor",
    "catalog-cache-service",
    "billing-engine",
    "auth-token-service",
    "edge-gateway",
    "telemetry-collector",
    "notification-dispatcher",
)


def extract_entities_from_doc(doc: dict[str, Any]) -> dict[str, list[str]]:
    """Extract referenced IDs, services, and components from one corpus document."""
    doc_id = str(doc.get("id", ""))
    text = f"{doc.get('title', '')}\n{doc.get('summary', '')}\n{doc.get('content', '')}"
    lower = text.lower()
    tags_lower = {str(t).lower() for t in doc.get("tags", [])}

    incidents = sorted(set(re.findall(r"\bINC-\d+\b", text)) - {doc_id})
    runbooks = sorted(set(re.findall(r"\bRB-\d+\b", text)) - {doc_id})
    adrs = sorted(set(re.findall(r"\bADR-\d+\b", text)) - {doc_id})
    prds = sorted(set(re.findall(r"\bPRD-\d+\b", text)) - {doc_id})

    components = [
        kw for kw in _COMPONENT_KEYWORDS if kw.lower() in lower or kw.lower() in tags_lower
    ]

    services: set[str] = set()
    primary_service = doc.get("service")
    if isinstance(primary_service, str) and primary_service:
        services.add(primary_service)
    for svc in _KNOWN_SERVICES:
        if svc in lower or svc in tags_lower:
            services.add(svc)

    return {
        "incidents": incidents,
        "runbooks": runbooks,
        "adrs": adrs,
        "prds": prds,
        "components": components,
        "services": sorted(services),
    }


class KnowledgeGraph:
    """Directed triple store with deterministic entity and multi-hop traversal queries."""

    def __init__(self) -> None:
        self.triples: list[tuple[str, str, str]] = []
        self._triple_set: set[tuple[str, str, str]] = set()
        self.entities: dict[str, dict[str, Any]] = {}
        self.documents: dict[str, dict[str, Any]] = {}

    def add_entity(self, entity_id: str, entity_type: str, **attributes: Any) -> None:
        existing = self.entities.get(entity_id, {})
        self.entities[entity_id] = {"id": entity_id, "type": entity_type, **existing, **attributes}

    def add_triple(self, subject: str, predicate: str, obj: str) -> None:
        triple = (subject, predicate, obj)
        if triple not in self._triple_set:
            self._triple_set.add(triple)
            self.triples.append(triple)

    def get_objects(self, subject: str, predicate: str | None = None) -> list[str]:
        s_low = subject.lower()
        return [
            obj
            for s, pred, obj in self.triples
            if s.lower() == s_low and (predicate is None or pred == predicate)
        ]

    def get_subjects(self, predicate: str | None, obj: str) -> list[str]:
        o_low = obj.lower()
        return [
            sub
            for sub, pred, o in self.triples
            if o.lower() == o_low and (predicate is None or pred == predicate)
        ]

    @classmethod
    def from_documents(cls, docs: list[dict[str, Any]]) -> KnowledgeGraph:
        """Build a KnowledgeGraph from structured corpus documents."""
        kg = cls()
        for doc in docs:
            doc_id = str(doc["id"])
            doc_type = str(doc.get("document_type", "document"))
            kg.documents[doc_id] = doc
            kg.add_entity(
                doc_id,
                doc_type,
                title=doc.get("title", ""),
                severity=doc.get("severity", ""),
                service=doc.get("service", ""),
            )

            refs = extract_entities_from_doc(doc)
            for comp in refs["components"]:
                kg.add_entity(comp, "Component")
            for svc in refs["services"]:
                kg.add_entity(svc, "Service")

            if doc_type == "postmortem" or doc_id.startswith("INC-"):
                for comp in refs["components"]:
                    kg.add_triple(doc_id, "causedBy", comp)
                for svc in refs["services"]:
                    kg.add_triple(doc_id, "affects", svc)
                for rb in refs["runbooks"]:
                    kg.add_triple(doc_id, "mitigatedBy", rb)
                for policy in refs["adrs"] + refs["prds"]:
                    kg.add_triple(doc_id, "violates", policy)
                for rel_inc in refs["incidents"]:
                    kg.add_triple(doc_id, "relatedTo", rel_inc)
            elif doc_type == "runbook" or doc_id.startswith("RB-"):
                for target in refs["components"] + refs["services"]:
                    kg.add_triple(doc_id, "covers", target)
            elif doc_type in ("adr", "prd") or doc_id.startswith(("ADR-", "PRD-")):
                for target in refs["components"] + refs["services"]:
                    kg.add_triple(doc_id, "governs", target)

        return kg

    @classmethod
    def from_default_dataset(cls, path: Path | None = None) -> KnowledgeGraph:
        """Load KnowledgeGraph from `src/incident_intelligence/data/raw/documents.json`."""
        target = path or _DEFAULT_DOCUMENTS_PATH
        docs = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_documents(docs)

    def find_incidents_by_component(self, component: str) -> list[str]:
        subs = self.get_subjects("causedBy", component)
        return sorted(s for s in subs if s.startswith("INC-"))

    def find_incidents_by_service(self, service: str) -> list[str]:
        subs = self.get_subjects("affects", service)
        return sorted(s for s in subs if s.startswith("INC-"))

    def find_runbooks_for_entity(self, entity: str) -> list[str]:
        """Find runbooks via direct `covers` or 2-hop incident `mitigatedBy` links."""
        direct = {s for s in self.get_subjects("covers", entity) if s.startswith("RB-")}
        if entity.startswith("INC-"):
            direct.update(o for o in self.get_objects(entity, "mitigatedBy") if o.startswith("RB-"))
            for comp in self.get_objects(entity, "causedBy"):
                direct.update(s for s in self.get_subjects("covers", comp) if s.startswith("RB-"))
        else:
            for inc in self.find_incidents_by_component(entity) + self.find_incidents_by_service(entity):
                direct.update(o for o in self.get_objects(inc, "mitigatedBy") if o.startswith("RB-"))
        return sorted(direct)

    def find_related_incidents(self, incident_id: str) -> list[str]:
        """2-hop inference: incidents sharing a cause, affected service, or violated policy."""
        related: set[str] = set(o for o in self.get_objects(incident_id, "relatedTo") if o.startswith("INC-"))
        for pred in ("causedBy", "affects", "violates"):
            for target in self.get_objects(incident_id, pred):
                for other in self.get_subjects(pred, target):
                    if other != incident_id and other.startswith("INC-"):
                        related.add(other)
        return sorted(related)

    def traverse_query(
        self,
        query: str,
        entities: list[str] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Execute deterministic KG traversal and return scored document hit records."""
        q_lower = query.lower()
        target_entities = list(entities or [])
        if not target_entities:
            for eid in self.entities:
                if eid.lower() in q_lower:
                    target_entities.append(eid)

        scored: dict[str, tuple[float, str]] = {}

        def record(doc_id: str, score: float, reason: str) -> None:
            prev = scored.get(doc_id)
            if prev is None or score > prev[0]:
                scored[doc_id] = (score, reason)

        wants_runbook = "runbook" in q_lower
        wants_similar = "similar" in q_lower or "related" in q_lower
        wants_policy = "policy" in q_lower or "policies" in q_lower or "adr" in q_lower or "violat" in q_lower

        for ent in target_entities:
            ent_upper = ent.upper()
            if ent_upper.startswith(("INC-", "RB-", "ADR-", "PRD-")):
                canon = ent_upper
                if canon in self.documents:
                    record(canon, 0.95, f"direct_entity:{canon}")
                if wants_runbook:
                    for rb in self.find_runbooks_for_entity(canon):
                        record(rb, 0.92, f"mitigated_by:{canon}")
                if wants_similar or not wants_runbook:
                    for rel in self.find_related_incidents(canon):
                        record(rel, 0.85, f"shared_relation:{canon}")
                if wants_policy:
                    for pol in self.get_objects(canon, "violates"):
                        record(pol, 0.90, f"violated_by:{canon}")
            else:
                if wants_runbook:
                    for rb in self.find_runbooks_for_entity(ent):
                        record(rb, 0.94, f"covers:{ent}")
                for inc in self.find_incidents_by_component(ent):
                    record(inc, 0.91, f"causedBy:{ent}")
                for inc in self.find_incidents_by_service(ent):
                    record(inc, 0.90, f"affects:{ent}")
                if wants_policy:
                    for pol in self.get_subjects("governs", ent):
                        record(pol, 0.88, f"governs:{ent}")

        ranked = sorted(scored.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_k]
        hits: list[dict[str, Any]] = []
        for doc_id, (score, relation) in ranked:
            doc = self.documents.get(doc_id, {})
            hits.append(
                {
                    "id": doc_id,
                    "title": doc.get("title", doc_id),
                    "score": round(score, 4),
                    "relation": relation,
                    "source": "knowledge_graph",
                    "summary": doc.get("summary", ""),
                }
            )
        return hits
