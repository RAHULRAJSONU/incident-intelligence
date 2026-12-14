# 01 — Ontology Fundamentals for Incident Intelligence RAG

Companion notes for [01_ontology_basics.py](file:///C:/ws/incident-intelligence/learn/ontology/01_ontology_basics.py).

## Ontology Design Principles
1. **Open World Assumption:** Absence of a fact in the graph does not imply the statement is false — enabling incremental knowledge updates as postmortems arrive.
2. **Unique Name Assumption:** Distinct identifiers (`INC-1001`, `INC-1004`, `RB-2001`, `ADR-3002`) map to distinct entities for exact cross-document linking.
3. **Domain-Specific Taxonomy:** Core classes (`Incident`, `Service`, `Component`, `Runbook`, `ADR`, `PRD`, `Protocol`, `Metric`, `Event`) connected by typed predicates (`causedBy`, `affects`, `violates`, `mitigatedBy`, `covers`, `governs`).
4. **Granularity Trade-offs:** Start with coarse classes (`Component` with `category`) and refine only when query patterns demand subclasses.
5. **Cardinality & Constraints:** Every SEV-1 incident requires `durationMinutes`; `causedBy` points to `Component | Service | Protocol`; documents must not self-reference.

## Core Terminology Reference

| Element | Example | Meaning |
|---|---|---|
| **Class** | `Incident`, `Runbook`, `ADR` | Category of domain entity |
| **Relationship** | `INC-1001 ii:causedBy HikariCP` | Directed typed edge between entities |
| **Attribute** | `INC-1001 ii:hasDuration 46` | Literal metadata value on an entity |
| **Reasoning** | Shared `HikariCP` / `customer-api` edge | Infers `INC-1001` ↔ `INC-1004` without a direct incident-to-incident edge |
