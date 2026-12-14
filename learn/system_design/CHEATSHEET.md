# AI Agent System Design Cheatsheet

## Pattern Selection Matrix

### Agent Pattern Selection

| Scenario | Pattern | Latency | Complexity | Code Example |
|----------|---------|---------|------------|--------------|
| One tool, sequential | **ReACT** | High | Low | `learn/09_langgraph.py` |
| Multiple independent tools | **ReWOO** | Low | Medium | `learn/14_react_rewoo.py` |
| Complex state machine | **LangGraph** | Medium | High | `learn/09_langgraph.py` |
| Multiple specialists | **Multi-Agent** | Variable | High | `learn/distributed_agents/` |

### RAG Pattern Selection

| Query Type | Best Pattern | Why | Code Example |
|------------|--------------|-----|--------------|
| Simple factual | **Naive RAG** | Fast, simple | `learn/05_vectors.py` |
| Complex, multi-hop | **Agentic RAG** | LLM controls search loop | `learn/27_rag_architectures.py` |
| Relationship-based | **Graph RAG** | Traverses entity relationships | `learn/27_rag_architectures.py` |
| Incomplete KB | **CRAG** | Fallback if retrieval fails | `learn/27_rag_architectures.py` |
| Mixed workload | **Adaptive RAG** | Skip RAG for simple queries | `learn/27_rag_architectures.py` |
| Multi-team data | **Federated RAG** | Parallel multiple KBs | `learn/27_rag_architectures.py` |
| Semantic + structured | **Ontology RAG** | Both vector and KG | `learn/ontology/` |

### Memory Type Selection

| Purpose | Memory Type | Storage | TTL |
|---------|-------------|---------|-----|
| Working conversation | **Session** | Redis | 24h |
| RAG knowledge base | **Semantic** | PostgreSQL + pgvector | Persistent |
| Structured incident records | **Episodic** | PostgreSQL | Persistent |
| Agent skills, runbook cache | **Procedural** | Redis | 1h |
| Analytics, metrics | **Long-term** | PostgreSQL | Persistent |

---

## Quick Reference: Architecture Diagrams (Mermaid)

### Agent Patterns

```mermaid
flowchart TD
    A[User Query] --> B[LLM: Analyze]
    B --> C[LLM: Choose Tool]
    C --> D[Execute Tool]
    D --> E{More Steps?}
    E -->|Yes| B
    E -->|No| F[Final Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style F fill:#d4edda,stroke:#333
    style B fill:#fff3cd,stroke:#333
    style D fill:#d6d8d9,stroke:#333
```

### Multi-Agent System

```mermaid
flowchart TD
    A[User Query] --> B[Orchestrator]
    B --> C[Triage Agent]
    C --> D{Task Type?}
    D -->|root_cause| E[Root Cause Agent]
    D -->|remediation| F[Remediation Agent]
    D -->|runbook| G[Runbook Agent]
    E --> H[Results Merge]
    F --> H
    G --> H
    H --> I[Final Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style I fill:#d4edda,stroke:#333
    style C fill:#fff3cd,stroke:#333
    style E fill:#d6d8d9,stroke:#333
    style F fill:#d6d8d9,stroke:#333
    style G fill:#d6d8d9,stroke:#333
```

### Memory Architecture

```mermaid
flowchart TB
    subgraph LLM["LLM Context"]
        A1[Working Memory]
        A2[Current Context]
    end
    
    subgraph Short_Term["Short-Term"]
        B1[Session Memory<br/>Redis]
        B2[Procedural Memory<br/>Redis]
    end
    
    subgraph Long_Term["Long-Term"]
        C1[Semantic Memory<br/>pgvector]
        C2[Episodic Memory<br/>PostgreSQL]
        C3[Long-Term Analytics<br/>PostgreSQL]
    end
    
    A1 --> B1
    A2 --> B1
    B1 --> C1
    B2 --> C3
    C1 --> C2
    C2 --> C3
    
    style LLM fill:#f8f9fa,stroke:#333
    style Short_Term fill:#e7f3ff,stroke:#333
    style Long_Term fill:#d4edda,stroke:#333
```

### RAG Variants

```mermaid
flowchart TD
    A[User Query] --> B[Intent Classifier]
    B --> C{Intent?}
    C -->|natural_language| D[Vector Search]
    C -->|structured| E[KG Traversal]
    C -->|hybrid| F[Both Methods]
    D --> G[Hybrid Synthesizer]
    E --> G
    F --> G
    G --> H[LLM Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style H fill:#d4edda,stroke:#333
    style B fill:#fff3cd,stroke:#333
    style D fill:#d6d8d9,stroke:#333
    style E fill:#d6d8d9,stroke:#333
```

### Production Pattern Selection

| Problem | Pattern | Code Example |
|---------|---------|--------------|
| Transient failures | **Retry + Backoff** | `learn/20_resiliency.py` |
| Persistent failures | **Circuit Breaker** | `learn/20_resiliency.py` |
| Runaway requests | **Timeout + Fallback** | `learn/20_resiliency.py` |
| Cost control | **Token Budget** | `learn/18_token_budget.py` |
| API limits | **Rate Limiting** | `learn/20_resiliency.py` |
| User retries | **Idempotency** | `learn/production_agents/02_failure_resilience.py` |
| Provider outage | **Fallback Providers** | `learn/20_resiliency.py` |
| Security attacks | **Injection Detection** | `learn/17_security.py` |
| Multi-tenant | **RBAC** | `learn/17_security.py` |
| Debugging | **Observability** | `learn/production_agents/01_tracing_and_budgets.py` |

---

## Quick Reference: Architecture Diagrams

### Multi-Agent System

```
┌──────────────────────────────────────────────────────────────┐
│                    MULTI-AGENT ORCHESTRATION                   │
│                                                               │
│  User Query                                                   │
│       │                                                       │
│       ▼                                                       │
│  ┌─────────────────────────────────────────────────────┐     │
│  │              ORCHESTRATOR                            │     │
│  │  - Accepts query                                     │     │
│  │  - Routes to appropriate specialist(s)               │     │
│  │  - Merges results, returns final answer               │     │
│  └──────────────────────────────┬─────────────────────────┘     │
│                                 │                                   │
│          ┌──────────────────────┼──────────────────────┐           │
│          │                      │                      │           │
│          ▼                      ▼                      ▼           │
│    ┌──────────┐    ┌──────────┐    ┌──────────┐             │
│    │ ROOT     │    │ REMEDI-  │    │ RUNBOOK  │             │
│    │ CAUSE    │    │ ATION    │    │          │             │
│    │          │    │          │    │          │             │
│    │  - Find  │    │  - Fix   │    │  - Find  │             │
│    │  - root  │    │  - steps │    │  - docs  │             │
│    │  - cause │    │  - action│    │  - for   │             │
│    └──────────┘    └──────────┘    └──────────┘             │
└───────────────────────────────────────────────────────────────┘
```

### Hybrid RAG

```
┌──────────────────────────────────────────────────────────────┐
│                    HYBRID RAG ARCHITECTURE                    │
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
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐    │
│  │ Vector Search │  │  KG Traversal │  │  Hybrid Both  │    │
│  └───────────────┘  └───────────────┘  └───────────────┘    │
│           │              │              │                     │
│           └──────────────┴──────────────┘                     │
│                           │                                   │
│                           ▼                                   │
│                    ┌───────────────────┐                     │
│                    │  Hybrid Synthesizer│                     │
│                    │ - Deduplicate     │                     │
│                    │ - Rank confidence │                     │
│                    └───────────────────┘                     │
└───────────────────────────────────────────────────────────────┘
```

### Memory Hierarchy

```
┌──────────────────────────────────────────────────────────────┐
│                      MEMORY HIERARCHY                         │
│                                                               │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │                  LLM (Context Window)                   │ │
│  │  - Working conversation                                 │ │
│  │  - Tool results                                         │ │
│  └─────────────────────────┬───────────────────────────────┘ │
│                            │                                  │
│        ┌───────────────────┼───────────────────┐             │
│        │                   │                   │             │
│        ▼                   ▼                   ▼             │
│  ┌───────────┐    ┌───────────────┐    ┌───────────────┐    │
│  │ SESSION   │    │  SEMANTIC     │    │  EPISODIC     │    │
│  │  (Redis)  │    │  (pgvector)   │    │  (PostgreSQL) │    │
│  │ - Messages│    │ - Documents   │    │ - Incidents   │    │
│  │ - Context │    │ - Embeddings  │    │ - Postmortems │    │
│  └───────────┘    └───────────────┘    └───────────────┘    │
│        │                   │                   │             │
│  ┌───────────┐    ┌───────────────┐    ┌───────────────┐    │
│  │ PROCEDURAL│    │  LONG-TERM    │    │  ANALYTICS    │    │
│  │  (Redis)  │    │  (PostgreSQL) │    │  (PostgreSQL) │    │
│  │ - Skills  │    │ - Aggregates  │    │ - Trends      │    │
│  │ - Runbooks│    │ - History     │    │ - Reporting   │    │
│  └───────────┘    └───────────────┘    └───────────────┘    │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

---

## Key Principles

### 1. Separation of Concerns
- **Triage agent** decides WHAT needs to be done
- **Specialist agents** decide HOW to do it
- **Orchestrator** coordinates the flow

### 2. Fail Fast, Fail Gracefully
- Hard timeouts prevent runaway loops
- Fallback strategies handle partial failures
- Idempotency prevents duplicate work

### 3. Observe First, Optimize Second
- Measure latency, cost, and quality
- Optimize the right bottleneck
- Don't premature optimize

### 4. Start Simple, Evolve Gradually
- Begin with ReACT pattern
- Add multi-agent coordination when needed
- Add advanced RAG when naive RAG isn't enough

---

## Learning Checklist

### Week 1: Core Concepts
- [ ] Understand 4 agent patterns and when to use each
- [ ] Understand 7 RAG variants and when to use each
- [ ] Know 5 memory types and their use cases
- [ ] Run `python learn/09_langgraph.py`
- [ ] Run `python learn/27_rag_architectures.py`

### Week 2: Multi-Agent Systems
- [ ] Build multi-agent orchestration with LangGraph
- [ ] Implement intent classification for query routing
- [ ] Understand A2A protocol (AgentCard, SendMessage)
- [ ] Run `python learn/distributed_agents/run_all.py`

### Week 3: Production Patterns
- [ ] Implement retry with exponential backoff
- [ ] Build circuit breaker for LLM failures
- [ ] Enforce token budgets
- [ ] Add LangSmith tracing

### Week 4: Integration
- [ ] Integrate intent classification into multi-agent system
- [ ] Connect ontology RAG to knowledge base
- [ ] Add production resiliency (retry, circuit breaker)
- [ ] Set up LangSmith observability

---

## Key Files Reference

### Agent Architectures
- `learn/09_langgraph.py` — LangGraph basics
- `learn/09_lcel.py` — LangChain expressions
- `learn/14_react_rewoo.py` — ReACT vs ReWOO
- `learn/distributed_agents/` — LangGraph multi-agent
- `learn/a2a_agents/` — A2A multi-agent

### RAG Architectures
- `learn/05_vectors.py` — Vector embeddings
- `learn/27_rag_architectures.py` — RAG variants
- `learn/ontology/` — Ontology RAG
- `learn/31_intent_classification.py` — Intent classification

### Production
- `learn/17_security.py` — Security patterns
- `learn/18_token_budget.py` — Token budgeting
- `learn/20_resiliency.py` — Resiliency patterns
- `learn/21_litellm_proxy.py` — LiteLLM proxy
- `learn/production_agents/` — Production patterns
- `learn/memory_system/` — Memory systems
- `learn/zero_trust_security/` — Zero trust security

---

## Architecture Decision Reference

| Decision | Pattern | Why |
|----------|---------|-----|
| Sequential tool use | **ReACT** | One tool after another |
| Parallel tools | **ReWOO** | Fast parallel execution |
| Complex state machine | **LangGraph** | State persistence, loops |
| Multiple specialists | **Multi-Agent** | Specialized expertise |
| Relationship queries | **Graph RAG** | Entity relationships |
| Semantic search | **Vector RAG** | "Find similar" queries |
| Incomplete KB | **CRAG** | Fallback strategy |
| Mixed workload | **Adaptive RAG** | Cost optimization |
| Multi-hop questions | **Agentic RAG** | LLM controls search loop |
| Working memory | **Session (Redis)** | Fast, short-term |
| Knowledge base | **Semantic (pgvector)** | Vector search |
| Incident records | **Episodic (PostgreSQL)** | Structured data |
| Agent skills | **Procedural (Redis)** | Fast lookup |
| Analytics | **Long-term (PostgreSQL)** | Historical data |

---

**Last Updated**: 2026-01-13