# Ontology-Enhanced RAG Tutorials

This directory contains interactive tutorials for implementing ontologies in RAG systems, specifically for the incident intelligence use case.

## Tutorials

### 1. `01_ontology_basics.py` - Ontology Fundamentals

**What you'll learn:**
- What is an ontology and why use it in RAG?
- Core ontology components: classes, properties, relationships, individuals
- Design principles for technical domain ontologies
- Knowledge graph representation using RDF-style triples

**Key concepts:**
- Open World Assumption
- Unique Name Assumption
- Domain-specific taxonomy
- Granularity trade-offs

**Example:** Define an incident intelligence ontology with:
- Classes: Incident, Service, Component, Runbook, ADR, PRD
- Relationships: causedBy, affects, mitigatedBy, violates, covers, governs
- Knowledge graph populated with sample incident data

---

### 2. `02_build_knowledge_graph.py` - Building Knowledge Graphs

**What you'll learn:**
- Parse documents and extract entities automatically
- Identify relationships between entities
- Populate knowledge graph with RDF-style triples
- Query the knowledge graph for structured answers

**Key features:**
- Entity extraction from document metadata and content
- Relationship extraction based on document types
- Graph operations: find related entities, traverse relationships
- Integration with existing RAG datasets

**Example:** Build a knowledge graph from the incident intelligence dataset with 24 documents and extract:
- 8 incidents (INC-1001 through INC-1008)
- 6 runbooks (RB-2001 through RB-2006)
- 5 ADRs (ADR-3001 through ADR-3005)
- 5 PRDs (PRD-4001 through PRD-4005)

---

### 3. `03_hybrid_rag_with_ontology.py` - Hybrid RAG Architecture

**What you'll learn:**
- Classify query intent (natural language vs structured vs hybrid)
- Route queries to appropriate retrieval method
- Execute multi-method retrieval and combine results
- Implement ontology-enhanced query rewriting

**Architecture:**
```
User Query
    ↓
Intent Classifier
    ↓
    ├─→ Natural Language → Vector Search → Hybrid Synthesizer → Answer
    ├─→ Structured     → KG Traversal   →
    └─→ Hybrid         → Both methods   →
```

**Key features:**
- Smart query routing based on intent detection
- Knowledge graph traversal for relationship-based queries
- Vector search for semantic/natural language queries
- Combined retrieval with deduplication and confidence scoring

**Example queries:**
- "Find incidents caused by HikariCP" → KG traversal
- "What runbooks cover PostgreSQL?" → KG traversal
- "What caused the customer API latency spike?" → Vector search
- "Show me similar incidents to INC-1001" → Hybrid

---

### 4. `04_evaluation.py` - Evaluation Metrics

**What you'll learn:**
- Standard RAG metrics: Precision@K, Recall@K, MRR, nDCG@K
- Ontology-specific metrics: coverage, multi-hop precision
- Hybrid RAG metrics: improvement over baseline, KG utilization

**Metrics:**

**Standard RAG:**
- Precision@3: Fraction of top-3 results that are relevant
- Recall@3: Fraction of relevant docs found in top-3
- MRR: Mean Reciprocal Rank (how quickly relevant docs appear)
- nDCG@K: Normalized Discounted Cumulative Gain

**Ontology-specific:**
- KG Coverage: % of relationships that are queryable
- Multi-hop Precision: Ability to answer complex questions
- Predicate distribution: What relationships are most used

**Hybrid RAG:**
- Vector-only vs hybrid Precision@3 comparison
- KG utilization rate: % of queries using knowledge graph
- nDCG improvement from hybrid approach

## Running the Tutorials

```bash
# Install dependencies
uv sync

# Run individual tutorials
uv run python learn/ontology/01_ontology_basics.py
uv run python learn/ontology/02_build_knowledge_graph.py
uv run python learn/ontology/03_hybrid_rag_with_ontology.py
uv run python learn/ontology/04_evaluation.py
```

## How to Use These Tutorials

1. **Start with basics**: Run `01_ontology_basics.py` to understand core concepts
2. **Build a KG**: Run `02_build_knowledge_graph.py` to see how to extract facts from documents
3. **Implement hybrid RAG**: Run `03_hybrid_rag_with_ontology.py` to combine vector search with KG
4. **Measure quality**: Run `04_evaluation.py` to evaluate your system

## Next Steps

After completing these tutorials, you can:

1. **Connect to production RAG**: Integrate the knowledge graph with your existing vector store
2. **Add LLM integration**: Use LLMs to enhance query rewriting and answer synthesis
3. **Scale to production**: Use a graph database (Neo4j, Amazon Neptune) for large-scale KGs
4. **Continuous improvement**: Track evaluation metrics and iterate on ontology design

## Questions?

Check the inline documentation in each tutorial file for detailed explanations and code comments.
