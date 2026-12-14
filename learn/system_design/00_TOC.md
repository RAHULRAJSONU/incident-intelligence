# Table of Contents: System Design Learning for AI Agent Systems

## Quick Navigation

### 🎯 Getting Started
- **[README.md](README.md)** — Main entry point, overview, quick start
- **[SUMMARY.md](SUMMARY.md)** — Complete summary of the learning curriculum
- **[JOURNEY.md](JOURNEY.md)** — Learning journey from zero to production

### 📚 Core Concepts
- **[01_OVERVIEW.md](01_OVERVIEW.md)** — Introduction to system design principles and patterns
- **[02_AGENT_ARCHITECTURES.md](02_AGENT_ARCHITECTURES.md)** — 4 agent patterns: ReACT, ReWOO, LangGraph, Multi-Agent
- **[03_RAG_ARCHITECTURES.md](03_RAG_ARCHITECTURES.md)** — 7 RAG variants: Naive, Graph, CRAG, Adaptive, Agentic, Federated, Ontology

### 🔧 Systems Architecture
- **[04_MEMORY_SYSTEMS.md](04_MEMORY_SYSTEMS.md)** — 5 memory types: Session, Semantic, Episodic, Procedural, Long-term

### 🚀 Production
- **[05_PRODUCTION_PATTERNS.md](05_PRODUCTION_PATTERNS.md)** — 10 production patterns: Retry, Circuit Breaker, Timeout, Budget, Rate Limit, Idempotency, Fallback, Security, RBAC, Observability

### 🔄 Integration
- **[06_INTEGRATION.md](06_INTEGRATION.md)** — How to use the learn/ folder for learning and integration

### 🎮 Demos & Reference
- **[07_DEMO.md](07_DEMO.md)** — Actual demo output and analysis
- **[CHEATSHEET.md](CHEATSHEET.md)** — Quick reference matrix and diagrams

---

## Learning Path

### Week 1: Core Concepts
1. Start with **[README.md](README.md)**
2. Read **[01_OVERVIEW.md](01_OVERVIEW.md)**
3. Read **[02_AGENT_ARCHITECTURES.md](02_AGENT_ARCHITECTURES.md)**
4. Read **[03_RAG_ARCHITECTURES.md](03_RAG_ARCHITECTURES.md)**
5. Run demo: `python learn/distributed_agents/run_all.py`

### Week 2: Multi-Agent Systems
1. Read **[04_MEMORY_SYSTEMS.md](04_MEMORY_SYSTEMS.md)**
2. Read **[06_INTEGRATION.md](06_INTEGRATION.md)**
3. Study `a2a_agents/` or `distributed_agents/`
4. Run demos: `python learn/a2a_agents/run_all.py` and `python learn/distributed_agents/run_all.py`

### Week 3: Production Patterns
1. Read **[05_PRODUCTION_PATTERNS.md](05_PRODUCTION_PATTERNS.md)**
2. Run demo: `uv run python -m learn.production_agents.01_tracing_and_budgets --mock` (see `learn/production_agents/`)
3. Set up LangSmith tracing
4. Add token budget enforcement

### Week 4+: Integration
1. Read **[CHEATSHEET.md](CHEATSHEET.md)** for quick reference
2. Build your own system
3. Deploy to production
4. Share and iterate

---

## Key Concepts at a Glance

### Agent Patterns
| Pattern | Use Case | Latency | Complexity |
|---------|----------|---------|------------|
| ReACT | Sequential tool use | High | Low |
| ReWOO | Parallel tools | Low | Medium |
| LangGraph | State machines | Medium | High |
| Multi-Agent | Specialized tasks | Variable | High |

### RAG Patterns
| Pattern | Solves | When to Use |
|---------|--------|-------------|
| Naive RAG | General Q&A | Baseline |
| Graph RAG | Relationship queries | Connected entities |
| CRAG | Knowledge gaps | Incomplete KB |
| Adaptive RAG | Mixed workload | High-volume |
| Agentic RAG | Multi-hop | Deep investigation |
| Federated RAG | Multi-source | Multi-team orgs |
| Ontology RAG | Semantic queries | Complex relationships |

### Memory Types
| Type | Duration | Purpose | Storage |
|------|----------|---------|---------|
| Session | 24h | Working context | Redis |
| Semantic | Persistent | RAG knowledge base | PostgreSQL + pgvector |
| Episodic | Persistent | Structured records | PostgreSQL |
| Procedural | 1h | Agent skills, runbook cache | Redis |
| Long-term | Persistent | Analytics | PostgreSQL |

### Production Patterns
| Pattern | When to Use |
|---------|-------------|
| Retry + Backoff | Transient failures |
| Circuit Breaker | Persistent failures |
| Timeout + Fallback | Runaway requests |
| Token Budget | Cost control |
| Rate Limiting | API limits |
| Idempotency | User retries |
| Fallback Providers | Provider outages |
| Injection Detection | Security |
| RBAC | Multi-tenant |
| Observability | Debugging |

---

## Architecture Diagrams

### Multi-Agent System
See **[02_AGENT_ARCHITECTURES.md](02_AGENT_ARCHITECTURES.md)** for full diagram

```
User Query → Orchestrator → Triage → Specialist Agents → Final Answer
```

### Hybrid RAG
See **[03_RAG_ARCHITECTURES.md](03_RAG_ARCHITECTURES.md)** for full diagram

```
User Query → Intent Classification → Vector Search / KG Traversal → Hybrid Synthesizer → Answer
```

### Memory Hierarchy
See **[04_MEMORY_SYSTEMS.md](04_MEMORY_SYSTEMS.md)** for full diagram

```
LLM Context ← Session ← Semantic/Episodic/Procedural/Long-term Memory
```

---

## Learning Outcomes

By the end of this curriculum, you will be able to:

1. **Select appropriate agent patterns** for different use cases
2. **Design multi-agent systems** with LangGraph or A2A
3. **Choose the right RAG variant** for your query types
4. **Implement hybrid RAG** with intent classification
5. **Design memory architecture** for different retention needs
6. **Add production resilience** with retry, circuit breaker, timeout
7. **Enforce cost control** with token budgets and rate limiting
8. **Set up observability** with LangSmith and OpenTelemetry
9. **Implement security patterns** with injection detection and RBAC
10. **Deploy to production** with full observability and monitoring

---

## Quick Reference

### Pattern Selection
See **[CHEATSHEET.md](CHEATSHEET.md)** for quick reference matrices

### Architecture Diagrams
See **[02_AGENT_ARCHITECTURES.md](02_AGENT_ARCHITECTURES.md)**, **[03_RAG_ARCHITECTURES.md](03_RAG_ARCHITECTURES.md)**, **[04_MEMORY_SYSTEMS.md](04_MEMORY_SYSTEMS.md)**

### Integration Guide
See **[06_INTEGRATION.md](06_INTEGRATION.md)** for how to use the learn/ folder

---

## Next Steps

1. **Read the README**: Start with **[README.md](README.md)**
2. **Follow the learning path**: Work through phases systematically
3. **Run the demos**: Execute code examples to see patterns in action
4. **Build your own system**: Apply patterns to your use case
5. **Share and iterate**: Contribute improvements and learnings

---

**Questions?** Check the inline documentation in each file for detailed explanations and code comments.