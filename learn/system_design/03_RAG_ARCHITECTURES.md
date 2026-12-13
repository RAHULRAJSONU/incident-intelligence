# RAG Architectures

## What is RAG?

**Retrieval-Augmented Generation (RAG)** combines:
- **Retrieval**: Find relevant documents from a knowledge base
- **Augmentation**: Inject retrieved documents into LLM prompt
- **Generation**: LLM answers using retrieved context

```
┌───────────────────────────────────────────────────────────────┐
│                      NAIVE RAG                                  │
│                                                               │
│  Query → Retrieve → Augment → Generate                       │
│         (Vector)   (Prompt)   (LLM)                          │
│                                                               │
│  Failure Modes:                                               │
│  - Retrieves wrong chunks                                     │
│  - Retrieved chunks are irrelevant islands                    │
│  - No self-correction loop                                    │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

---

## Pattern 1: Naive RAG (Baseline)

**Pipeline**: Query → Retrieve → Generate

```
┌───────────────────────────────────────────────────────────────┐
│                   NAIVE RAG FLOW                                │
│                                                               │
│  User Query                                                   │
│       │                                                       │
│       ▼                                                       │
│  ┌──────────────────┐    ┌──────────────────┐                │
│  │   Vector Store   │    │    LLM Prompt    │                │
│  │                  │    │                  │                │
│  │ - incidents.tsv  │────▶│ - Query         │                │
│  │ - runbooks.tsv   │    │ - Context:        │                │
│  │ - ADRs.tsv       │    │   [retrieved]     │                │
│  │ - PRDs.tsv       │    │ - Question        │                │
│  └──────────────────┘    └──────────────────┘                │
│                                 │                             │
│                                 ▼                             │
│                            ┌───────────┐                      │
│                            │   LLM     │                      │
│                            │ (Answer)  │                      │
│                            └───────────┘                      │
└───────────────────────────────────────────────────────────────┘
```

### When to Use
- Baseline system
- Simple Q&A over documents
- Fast prototyping

### Failure Modes
- **Irrelevant retrieval**: Vector search finds similar but irrelevant chunks
- **No self-correction**: If retrieval is poor, generation is poor
- **No relationship understanding**: Can't answer "What connects A to B?"

---

## Pattern 2: Corrective RAG (CRAG)

**Innovation**: Grade retrieved chunks → fallback if quality is low

```
┌───────────────────────────────────────────────────────────────┐
│                   CORRECTIVE RAG (CRAG)                         │
│                                                               │
│  Query → Retrieve → Grade → [if bad → fallback KB] → Generate │
│                                                               │
│  How it works:                                                │
│  1. Retrieve top-K chunks                                     │
│  2. Grade relevance (LLM or metrics)                          │
│  3. If grade < threshold:                                     │
│     - Fall back to web search or broader KB                  │
│     - Or retry with expanded query                            │
│  4. Generate answer                                           │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### When to Use
- Incomplete knowledge base
- Need fallback strategy
- Quality-critical applications

### Code Pattern

```python
def corrective_rag(query: str) -> str:
    # Step 1: Retrieve
    chunks = vector_search(query, k=5)
    
    # Step 2: Grade relevance
    grade_prompt = f"""
        Context: {chunks}
        Question: {query}
        Are these chunks relevant? Yes/No.
    """
    is_relevant = llm.invoke(grade_prompt)
    
    # Step 3: Fallback if poor quality
    if is_relevant == "No":
        chunks = web_search(query)  # Fallback
    
    # Step 4: Generate
    return generate_answer(query, chunks)
```

---

## Pattern 3: Adaptive RAG

**Innovation**: Route query BEFORE retrieval based on complexity

```
┌───────────────────────────────────────────────────────────────┐
│                   ADAPTIVE RAG                                  │
│                                                               │
│  Query → Router → [memory / rag / agentic path]               │
│                                                               │
│  Routing signals:                                             │
│  - Simple factual → answer from model memory                  │
│  - Knowledge-based → standard RAG                            │
│  - Multi-hop/complex → agentic RAG                            │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### When to Use
- Mixed workload (factual + complex queries)
- Cost optimization (skip RAG for simple queries)
- High-volume applications

### Example Routing

```python
def adaptive_rag(query: str) -> str:
    # Step 1: Classify query complexity
    classification = classify_query(query)
    
    if classification == "simple":
        # Use model memory (no retrieval)
        return llm.invoke(query)
    
    elif classification == "knowledge":
        # Standard RAG
        chunks = retrieve(query)
        return generate(query, chunks)
    
    elif classification == "complex":
        # Agentic RAG (multi-hop)
        return agentic_rag(query)
```

---

## Pattern 4: Agentic RAG

**Innovation**: LLM controls the entire retrieval loop

```
┌───────────────────────────────────────────────────────────────┐
│                   AGENTIC RAG                                   │
│                                                               │
│  Query → Plan search → Retrieve → Assess sufficiency          │
│              │              │              │                   │
│              └──────────────┴──────────────┘                   │
│                          │                                    │
│                          ▼                                    │
│                    Generate Answer                            │
│                                                               │
│  Key difference from ReACT:                                   │
│  - LLM writes its own search queries                          │
│  - LLM decides WHEN retrieval is sufficient                   │
│  - Iterative refinement loop                                  │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### When to Use
- Multi-hop questions
- Complex investigations
- When you need iterative refinement

### Example Flow

```python
def agentic_rag(query: str) -> str:
    max_iterations = 3
    search_query = query
    
    for i in range(max_iterations):
        # Step 1: LLM decides what to search for
        search_plan = llm.invoke(f"""
            Current query: {search_query}
            What should we search for to find this information?
        """)
        
        # Step 2: Retrieve
        chunks = vector_search(search_plan)
        
        # Step 3: Assess sufficiency
        assessment = llm.invoke(f"""
            Question: {query}
            Retrieved: {chunks}
            Is this sufficient to answer? Yes/No.
        """)
        
        if assessment == "Yes":
            break
        
        # Step 4: Refine search query
        search_query = llm.invoke(f"""
            Retrieved was insufficient. What's a better search query?
        """)
    
    # Generate final answer
    return generate_answer(query, chunks)
```

---

## Pattern 5: Graph RAG

**Innovation**: Knowledge as a graph (nodes = entities, edges = relationships)

```
┌───────────────────────────────────────────────────────────────┐
│                    GRAPH RAG                                    │
│                                                               │
│  Knowledge Representation:                                    │
│  - Nodes: Entities (INC-1001, HikariCP, PostgreSQL)          │
│  - Edges: Relationships (causedBy, affects, references)      │
│                                                               │
│  Query Pattern: Graph traversal instead of keyword search    │
│                                                               │
│  Example: "What connects INC-1001 to ADR-3002?"             │
│      → Find INC-1001 node                                     │
│      → Traverse edges (causedBy, references)                  │
│      → Find ADR-3002 node                                     │
│      → Return path                                            │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### When to Use
- Relationship-based queries
- "What connects X to Y?" questions
- Need to understand entity relationships

### Example Graph

```
┌───────────────────────────────────────────────────────────────┐
│                   KNOWLEDGE GRAPH                              │
│                                                               │
│  ┌────────────┐      causedBy      ┌────────────┐             │
│  │  INC-1001  │ ──────────────────▶ │ HikariCP │             │
│  │ (Incident) │                     │ (Service)│             │
│  └────────────┘                     └────────────┘             │
│         │                                                    │
│         │ references                                         │
│         ▼                                                    │
│  ┌────────────┐                                              │
│  │ ADR-3002   │                                              │
│  │ (Decision) │                                              │
│  └────────────┘                                              │
│                                                               │
│  Query: "What caused INC-1001?" → Find INC-1001 → Follow     │
│  incoming edges → "causedBy: HikariCP"                       │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### Code Pattern (from `27_rag_architectures.py`)

```python
# Graph representation
GRAPH = {
    "nodes": {
        "INC-1001": {"type": "incident", "severity": "SEV-1"},
        "HikariCP": {"type": "service"},
        "ADR-3002": {"type": "adr"},
    },
    "edges": [
        ("INC-1001", "HikariCP", "causedBy"),
        ("INC-1001", "ADR-3002", "references"),
    ],
}

def graph_rag(query: str) -> str:
    # Parse query to find seed entities
    entities = extract_entities(query)
    
    # Traverse graph from seed entities
    path = traverse_graph(entities)
    
    # Generate answer from path
    return generate_answer(query, path)
```

---

## Pattern 6: Federated RAG

**Innovation**: Query multiple knowledge stores in parallel

```
┌───────────────────────────────────────────────────────────────┐
│                   FEDERATED RAG                                 │
│                                                               │
│  Query → [incidents + runbooks + ADRs + PRDs] → Merge → Gen  │
│                                                               │
│  Each KB can be:                                              │
│  - Different vector store                                     │
│  - Different indexing strategy                                │
│  - Managed by different team                                  │
│                                                               │
│  Results are merged (deduplicated, ranked) before generation │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### When to Use
- Multi-team organizations
- Siloed data sources
- Different relevance for different KBs

---

## Pattern 7: Ontology-Enhanced RAG

**Innovation**: Knowledge as structured ontology + graph + vector

```
┌───────────────────────────────────────────────────────────────┐
│               ONTOLOGY-ENHANCED RAG                             │
│                                                               │
│  User Query                                                   │
│       │                                                       │
│       ▼                                                       │
│  ┌──────────────────┐    Intent Classification               │
│  │   Intent Class   │    ├─ natural_language → vector        │
│  │   (Classifier)   │    ├─ structured → KG traversal        │
│  │                  │    └─ hybrid → both                   │
│  └──────────────────┘                                        │
│           │              │              │                     │
│           ▼              ▼              ▼                     │
│    ┌─────────┐    ┌───────────┐    ┌───────────┐             │
│    │ Vector  │    │  KG       │    │  Hybrid   │             │
│    │ Search  │    │  Traversal│    │  Both     │             │
│    └─────────┘    └───────────┘    └───────────┘             │
│           │              │              │                     │
│           └──────────────┴──────────────┘                     │
│                           │                                   │
│                           ▼                                   │
│                    ┌───────────────┐                          │
│                    │ Hybrid        │                          │
│                    │ Synthesizer   │                          │
│                    └───────────────┘                          │
│                           │                                   │
│                           ▼                                   │
│                       Answer                                  │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### Benefits over Naive RAG
1. **Relationships**: Finds entities via relationships, not keywords
2. **Semantic expansion**: Automatically finds related concepts
3. **Reasoning**: Infer new facts from existing ones
4. **Disambiguation**: "Cache" could mean Redis, CDN, or CPU cache

### When to Use
- Domain with complex relationships
- Need semantic query expansion
- Multiple document types that need cross-referencing

---

## Pattern Selection Guide

| Query Type | Best Pattern | Why |
|------------|--------------|-----|
| Simple factual | Naive RAG | Fast, simple |
| Complex, multi-hop | Agentic RAG | LLM controls search loop |
| Relationship-based | Graph RAG | Traverses entity relationships |
| Incomplete KB | CRAG | Fallback if retrieval fails |
| Mixed workload | Adaptive RAG | Skip RAG for simple queries |
| Multi-team data | Federated RAG | Parallel multiple KBs |
| Semantic + structured | Ontology RAG | Both vector and KG |

---

## Case Study: Incident Intelligence RAG

```
┌─────────────────────────────────────────────────────────────────┐
│              INCIDENT INTELLIGENCE RAG ARCHITECTURE              │
│                                                                 │
│  User Query: "What was the root cause of INC-1001?"           │
│       │                                                         │
│       ▼                                                         │
│  ┌──────────────────────────────────────────────────────┐      │
│  │ Intent Classification (learn/31_intent_classification)│     │
│  │ - Input: query                                       │     │
│  │ - Output: intent=natural_language, confidence=0.95  │     │
│  └──────────────────────────────────────────────────────┘      │
│                              │                                  │
│        ┌─────────────────────┼─────────────────────┐          │
│        │                     │                     │          │
│        ▼                     ▼                     ▼          │
│  ┌───────────────┐    ┌───────────────┐    ┌───────────────┐ │
│  │ Natural Lang. │    │  Structured   │    │   Hybrid      │ │
│  │ → Vector      │    │  → KG         │    │   → Both      │ │
│  │   Search      │    │    Traversal  │    │               │ │
│  └───────────────┘    └───────────────┘    └───────────────┘ │
│        │                     │                     │          │
│        └─────────────────────┴─────────────────────┘          │
│                              │                                  │
│                              ▼                                  │
│                    ┌───────────────────┐                      │
│                    │  Hybrid Synthesizer│                      │
│                    │ - Deduplicate     │                      │
│                    │ - Rank by confidence│                    │
│                    │ - Merge results   │                      │
│                    └───────────────────┘                      │
│                              │                                  │
│                              ▼                                  │
│                         ┌─────────┐                            │
│                         │  LLM    │                            │
│                         │(Answer) │                            │
│                         └─────────┘                            │
└─────────────────────────────────────────────────────────────────┘
```

**Key Features**:
1. **Intent Classification**: Routes queries to appropriate retrieval method
2. **Multiple Retrieval Methods**: Vector search for natural language, KG traversal for structured queries
3. **Hybrid Synthesizer**: Combines results from multiple sources
4. **Confidence Scoring**: Weights results by retrieval confidence

---

## Next: Memory Systems → [04_MEMORY_SYSTEMS.md](04_MEMORY_SYSTEMS.md)