# System Design Learning - Summary

## What This Creates

A **system design learning curriculum** for AI agent systems, using the Incident Intelligence codebase as a real-world example.

## Files Created

| File | Purpose | Lines | Size | Status |
|------|---------|-------|------|--------|
| `README.md` | Main entry point, overview, quick start | 150 | 14.7 KB | ✅ |
| `00_TOC.md` | Table of contents and quick navigation | 80 | 6 KB | ✅ |
| `01_OVERVIEW.md` | Introduction, principles, pattern selection | 120 | 2.7 KB | ✅ |
| `02_AGENT_ARCHITECTURES.md` | 4 agent patterns with diagrams | 300 | 19.8 KB | ✅ |
| `03_RAG_ARCHITECTURES.md` | 7 RAG variants with diagrams | 350 | 23.2 KB | ✅ |
| `04_MEMORY_SYSTEMS.md` | 5 memory types with examples | 300 | 18.9 KB | ✅ |
| `05_PRODUCTION_PATTERNS.md` | 10 production patterns | 400 | 26.3 KB | ✅ |
| `06_INTEGRATION.md` | Integration guide for learn/ folder | 250 | 18.6 KB | ✅ |
| `07_DEMO.md` | Actual demo output and analysis | 200 | 9.5 KB | ✅ |
| `CHEATSHEET.md` | Quick reference matrix and diagrams | 150 | 13.9 KB | ✅ |
| `JOURNEY.md` | Learning journey from zero to production | 150 | 8.3 KB | ✅ |
| `SUMMARY.md` | Complete summary of the curriculum | 100 | 15.1 KB | ✅ |
| `ARCHITECTURE_DIAGRAMS.md` | **All Mermaid diagrams** | 200 | 20 KB | ✅ |

**Total**: ~2,200 lines, ~177 KB of comprehensive system design documentation

---

## Architecture Diagrams

All architecture diagrams are in **Mermaid** format for easy visualization. See:

- **[ARCHITECTURE_DIAGRAMS.md](ARCHITECTURE_DIAGRAMS.md)** - Complete Mermaid diagram reference
- **[CHEATSHEET.md](CHEATSHEET.md)** - Quick reference with Mermaid examples
- **[00_TOC.md](00_TOC.md)** - Table of contents with diagram links

---

## Learning Path

### Phase 1: Core Concepts (Week 1)
- [ ] Read `README.md` - Overview and quick start
- [ ] Read `01_OVERVIEW.md` - Introduction and principles
- [ ] Read `02_AGENT_ARCHITECTURES.md` - 4 agent patterns
- [ ] Read `03_RAG_ARCHITECTURES.md` - 7 RAG variants
- [ ] Run demo: `python learn/distributed_agents/run_all.py`

### Phase 2: Multi-Agent Systems (Week 2)
- [ ] Read `04_MEMORY_SYSTEMS.md` - 5 memory types
- [ ] Study `a2a_agents/` or `distributed_agents/`
- [ ] Read `06_INTEGRATION.md` - Integration guide
- [ ] Add intent classification from `31_intent_classification.py`

### Phase 3: Production Patterns (Week 3)
- [ ] Read `05_PRODUCTION_PATTERNS.md` - 10 production patterns
- [ ] Run demo: `uv run python -m learn.production_agents.03_production_server --mock`
- [ ] Set up LangSmith tracing
- [ ] Add token budget enforcement

### Phase 4: Integration (Week 4+)
- [ ] Build mini-project integrating patterns
- [ ] Deploy to production with observability
- [ ] Continuous learning and iteration

---

## Key Concepts

### Agent Architectures

| Pattern | Use Case | Latency | Complexity |
|---------|----------|---------|------------|
| **ReACT** | Sequential tool use | High | Low |
| **ReWOO** | Parallel tools | Low | Medium |
| **LangGraph** | State machines | Medium | High |
| **Multi-Agent** | Specialized tasks | Variable | High |

### RAG Architectures

| Pattern | Solves | When to Use |
|---------|--------|-------------|
| **Naive RAG** | General Q&A | Baseline |
| **Graph RAG** | Relationship queries | Connected entities |
| **CRAG** | Knowledge gaps | Incomplete KB |
| **Adaptive RAG** | Mixed workload | High-volume |
| **Agentic RAG** | Multi-hop | Deep investigation |
| **Federated RAG** | Multi-source | Multi-team orgs |
| **Ontology RAG** | Semantic queries | Complex relationships |

### Memory Types

| Type | Duration | Purpose | Storage |
|------|----------|---------|---------|
| **Session** | 24h | Working context | Redis |
| **Semantic** | Persistent | RAG knowledge base | PostgreSQL + pgvector |
| **Episodic** | Persistent | Structured records | PostgreSQL |
| **Procedural** | 1h | Agent skills, runbook cache | Redis |
| **Long-term** | Persistent | Analytics | PostgreSQL |

### Production Patterns

| Pattern | When to Use |
|---------|-------------|
| **Retry + Backoff** | Transient failures |
| **Circuit Breaker** | Persistent failures |
| **Timeout + Fallback** | Runaway requests |
| **Token Budget** | Cost control |
| **Rate Limiting** | API limits |
| **Idempotency** | User retries |
| **Fallback Providers** | Provider outages |
| **Injection Detection** | Security |
| **RBAC** | Multi-tenant |
| **Observability** | Debugging |

---

## Architecture Diagrams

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

## Quick Reference: Pattern Selection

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

## Integration with learn/ Folder

### How to Use the learn/ Folder for Learning

| Week | Focus | Files to Read | Demo Files | Learning Goal |
|------|-------|---------------|------------|---------------|
| 1 | Core Concepts | `01_OVERVIEW.md`, `02_AGENT_ARCHITECTURES.md`, `03_RAG_ARCHITECTURES.md` | `distributed_agents/run_all.py` | Understand agent patterns and RAG variants |
| 2 | Multi-Agent | `04_MEMORY_SYSTEMS.md`, `06_INTEGRATION.md` | `a2a_agents/run_all.py` | Build multi-agent systems |
| 3 | Production | `05_PRODUCTION_PATTERNS.md` | `production_agents/` | Add production patterns |
| 4+ | Integration | `06_INTEGRATION.md`, `CHEATSHEET.md` | Custom project | Build your own system |

---

## Next Steps

1. **Read the README**: Start with the main entry point
2. **Follow the learning path**: Work through phases systematically
3. **Run the demos**: Execute code examples to see patterns in action
4. **Build your own system**: Apply patterns to your use case
5. **Share and iterate**: Contribute improvements and learnings

---

## Questions?

Check the inline documentation in each file for detailed explanations and code comments.