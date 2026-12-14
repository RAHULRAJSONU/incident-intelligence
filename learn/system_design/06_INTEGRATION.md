# Integration Guide

## How the learn/ Folder Fits Together

The `learn/` folder contains **29+ Python files** covering all aspects of AI agent development. This guide shows how to use them for learning system design.

---

## Learning Path

### Phase 1: Core Concepts (Week 1)

| File | Topic | Time | Key Takeaways |
|------|-------|------|---------------|
| `02_prompts.py` | Prompt Engineering | 30 min | System prompts, few-shot, CoT, RAG prompts |
| `05_vectors.py` | Vector Embeddings | 30 min | Embeddings, similarity search, semantic memory |
| `06_structured_output.py` | Structured Outputs | 20 min | Pydantic models, type safety, JSON outputs |
| `08_agent_tools.py` | Agent Tools | 30 min | Tool calling, function definitions, error handling |

### Phase 2: Agent Architectures (Week 2)

| File | Topic | Time | Key Takeaways |
|------|-------|------|---------------|
| `09_langgraph.py` | LangGraph Basics | 45 min | State machines, nodes, edges, conditional routing |
| `09_lcel.py` | LangChain Expressions | 30 min | Chain composition, pipeline patterns |
| `14_react_rewoo.py` | ReACT vs ReWOO | 45 min | Sequential vs parallel execution, latency comparison |
| `26_multi_agent_communication.py` | Multi-Agent | 45 min | Agent coordination, message passing, fan-out |

### Phase 3: Multi-Agent Systems (Week 3)

| File | Topic | Time | Key Takeaways |
|------|-------|------|---------------|
| `a2a_agents/` | A2A Protocol | 1 hour | AgentCard discovery, SendMessageRequest, A2A spec |
| `distributed_agents/` | LangGraph Multi-Agent | 1 hour | Graph state machines, checkpointer, idempotency |
| `31_intent_classification.py` | Intent Classification | 30 min | Query routing, intent categories, confidence scoring |

### Phase 4: Production Considerations (Week 4)

| File | Topic | Time | Key Takeaways |
|------|-------|------|---------------|
| `17_security.py` | Security | 30 min | Prompt injection, RBAC, input sanitization |
| `18_token_budget.py` | Token Budgeting | 30 min | Cost control, budget enforcement |
| `19_multi_llm.py` | Model Selection | 30 min | Tiered routing, nano/mid/frontier models |
| `20_resiliency.py` | Resiliency | 30 min | Retry, circuit breaker, fallback, timeout |
| `21_litellm_proxy.py` | LiteLLM Proxy | 30 min | Virtual keys, budget management, routing |

### Phase 5: RAG Architectures (Week 5)

| File | Topic | Time | Key Takeaways |
|------|-------|------|---------------|
| `27_rag_architectures.py` | RAG Variants | 1 hour | Naive, Graph, CRAG, Adaptive, Agentic, Federated |
| `production_agents/` | Production Agents | 1 hour | LangSmith tracing, budgets, failure edge cases |
| `25_rag_evals_and_optimization.py` | RAG Evaluation | 45 min | Faithfulness, relevance, context metrics |

### Phase 6: Memory Systems (Week 6)

| File | Topic | Time | Key Takeaways |
|------|-------|------|---------------|
| `memory_system/` | Memory Systems | 1 hour | Session, semantic, episodic, procedural, long-term |
| `ontology/` | Ontology RAG | 2 hours | Knowledge graphs, entity extraction, hybrid retrieval |

### Phase 7: Real-World Integration (Week 7+)

| Topic | How to Use |
|-------|------------|
| **Intent Classification** | Use `31_intent_classification.py` to route queries in your multi-agent system |
| **Ontology RAG** | Use `ontology/` tutorials to build structured knowledge base |
| **A2A Protocol** | Use `a2a_agents/` as reference for agent-to-agent communication |
| **LangGraph Patterns** | Use `distributed_agents/` as template for stateful orchestration |

---

## Integration Examples

### Example 1: Build Multi-Agent System

Start with `distributed_agents/` or `a2a_agents/`:

```python
# 1. Define agent types
from learn.distributed_agents.shared import IncidentState

# 2. Build graph with LangGraph
from learn.distributed_agents.orchestrator import build_graph
graph = build_graph(checkpointer=MemorySaver())

# 3. Run queries
state = {"query": "What was the root cause of INC-1001?"}
result = graph.invoke(state, config={"configurable": {"thread_id": "session-123"}})
```

### Example 2: Add Intent Classification

Add `31_intent_classification.py` for query routing:

```python
from incident_intelligence.intent.classifier import IntentClassifier
from incident_intelligence.intent.router import IntentRouter

classifier = IntentClassifier()
intent, metadata = classifier.classify("Find incidents caused by HikariCP")

router = IntentRouter()
routing = router.route("Find incidents caused by HikariCP")
```

### Example 3: Hybrid RAG with Ontology

Use `ontology/` (runnable scripts, or load via `importlib` / shared helper) for structured + vector search:

```python
import importlib

hybrid_mod = importlib.import_module("learn.ontology.03_hybrid_rag_with_ontology")

# 1. Classify query
intent, params = hybrid_mod.classify_query_intent(query)

# 2. Route to appropriate retrieval
kg = hybrid_mod.build_sample_knowledge_graph()
if intent == hybrid_mod.QueryIntent.STRUCTURED:
    results = kg.get_objects("INC-1001", "causedBy")
elif intent == hybrid_mod.QueryIntent.NATURAL_LANGUAGE:
    results = hybrid_mod.VectorStore().search(query)
else:
    results = hybrid_mod.hybrid_retrieve(query, kg, hybrid_mod.VectorStore())
```

### Example 4: Production with Observability

Add LangSmith tracing from `learn/production_agents/01_tracing_and_budgets.py`:

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_PROJECT=incident-intelligence
export LANGCHAIN_API_KEY=ls__...
```

```python
from langchain_core.tracers.context import tracing_v2_enabled

with tracing_v2_enabled():
    result = graph.invoke(state)
    # Traces automatically sent to LangSmith
```

### Example 5: Token Budget Enforcement

Add budget from `18_token_budget.py`:

```python
from learn.token_budget import TokenBudget

budget = TokenBudget(
    max_prompt_tokens=50000,
    max_completion_tokens=10000,
    max_cost_usd=0.10
)

# Before LLM call
budget.record(prompt_tokens, completion_tokens)

response = llm.invoke(messages)

# Record actual usage
budget.record(actual_prompt_tokens, actual_completion_tokens)
```

---

## Architecture Diagram Integration

### Agent System Architecture (from `a2a_agents/`)

```
┌──────────────────────────────────────────────────────────────┐
│                    MULTI-AGENT SYSTEM                         │
│                                                               │
│  User Query                                                   │
│       │                                                       │
│       ▼                                                       │
│  ┌──────────────────┐    ┌──────────────────┐               │
│  │  Orchestrator    │    │  Intent          │               │
│  │                  │    │  Classification  │               │
│  │ - Accept query   │    │ - Classify query │               │
│  │ - Route agents   │    │ - Determine      │               │
│  │ - Merge results  │    │   specialists    │               │
│  └──────────────────┘    └──────────────────┘               │
│         │                       │                            │
│         ▼                       ▼                            │
│  ┌──────────────┐    ┌─────────────────┐                    │
│  │ Triage Agent │    │ Specialist Agents│                    │
│  │              │    │                 │                    │
│  │ - Classify   │    │ - Root cause    │                    │
│  │ - Route      │    │ - Remediation   │                    │
│  └──────────────┘    │ - Runbook       │                    │
│                      │ - Triage        │                    │
│                      └─────────────────┘                    │
│                                                               │
│  Communication: A2A Protocol (AgentCard + SendMessage)       │
└──────────────────────────────────────────────────────────────┘
```

### RAG Architecture (from `27_rag_architectures.py`)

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
│                           │                                   │
│                           ▼                                   │
│                        ┌─────────┐                            │
│                        │  LLM    │                            │
│                        │(Answer) │                            │
│                        └─────────┘                            │
└──────────────────────────────────────────────────────────────┘
```

### Memory Architecture (from `learn/memory_system/`)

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

## Project Structure Reference

### learn/ Folder Structure

```
learn/
├── 02_prompts.py                          # Prompt engineering
├── 05_vectors.py                          # Vector embeddings
├── 06_structured_output.py               # Pydantic models
├── 08_agent_tools.py                     # Tool calling
├── 09_langgraph.py                       # LangGraph basics
├── 09_lcel.py                            # LangChain expressions
├── 14_react_rewoo.py                     # ReACT vs ReWOO
├── 15_evals.py                           # Evaluation metrics
├── 17_security.py                        # Security patterns
├── 18_token_budget.py                    # Budget enforcement
├── 19_multi_llm.py                       # Model selection
├── 20_resiliency.py                      # Resiliency patterns
├── 21_litellm_proxy.py                   # LiteLLM proxy
├── 22_observability.py                   # LangSmith, OTel
├── 23_conditional_llm_routing.py         # Model routing
├── 24_virtual_keys.py                    # Virtual keys
├── 25_rag_evals_and_optimization.py      # RAG evals
├── 26_multi_agent_communication.py       # Multi-agent comms
├── 27_rag_architectures.py               # RAG variants
├── production_agents/                    # Production patterns (tracing, budgets, resilience, server)
├── memory_system/                        # Memory systems (session, procedural, semantic, episodic, orchestrator)
├── zero_trust_security/                  # Zero trust (signatures, tokens, RBAC, rate limits)
├── 31_intent_classification.py           # Intent routing
├── ontology/                             # Ontology RAG
│   ├── 01_ontology_basics.py
│   ├── 02_build_knowledge_graph.py
│   ├── 03_hybrid_rag_with_ontology.py
│   └── 04_evaluation.py
├── a2a_agents/                           # A2A multi-agent
│   ├── agent_factory.py
│   ├── orchestrator.py
│   ├── triage_agent.py
│   ├── rootcause_agent.py
│   ├── remediation_agent.py
│   ├── runbook_agent.py
│   └── run_all.py
└── distributed_agents/                   # LangGraph multi-agent
    ├── agent_base.py
    ├── orchestrator.py
    ├── shared.py
    ├── triage_agent.py
    ├── rootcause_agent.py
    ├── remediation_agent.py
    ├── runbook_agent.py
    └── run_all.py
```

---

## Learning Checklist

### Phase 1: Core Concepts
- [ ] Understand system prompts vs user prompts
- [ ] Know when to use few-shot vs chain-of-thought
- [ ] Understand vector embeddings and similarity search
- [ ] Know how to enforce structured outputs with Pydantic
- [ ] Understand tool calling patterns

### Phase 2: Agent Architectures
- [ ] Explain ReACT vs ReWOO latency tradeoffs
- [ ] Build a LangGraph state machine
- [ ] Understand conditional routing
- [ ] Know when to use multi-agent vs single agent

### Phase 3: Multi-Agent Systems
- [ ] Explain A2A protocol (AgentCard, SendMessage)
- [ ] Build multi-agent orchestration with LangGraph
- [ ] Implement intent classification for query routing
- [ ] Understand parallel fan-out patterns

### Phase 4: Production Considerations
- [ ] Implement retry with exponential backoff
- [ ] Build circuit breaker for LLM failures
- [ ] Enforce token budgets
- [ ] Add LangSmith tracing
- [ ] Implement prompt injection detection

### Phase 5: RAG Architectures
- [ ] Explain 7 RAG variants and when to use each
- [ ] Build Graph RAG for relationship queries
- [ ] Implement Hybrid RAG with intent classification
- [ ] Evaluate RAG with faithfulness and relevance metrics

### Phase 6: Memory Systems
- [ ] Implement 5 types of memory (session, semantic, episodic, procedural, long-term)
- [ ] Build hybrid retrieval (vector + KG)
- [ ] Understand memory hierarchy and TTL management

### Phase 7: Real-World Integration
- [ ] Integrate intent classification into multi-agent system
- [ ] Connect ontology RAG to knowledge base
- [ ] Add production resiliency (retry, circuit breaker)
- [ ] Set up LangSmith observability

---

## Next Steps

1. **Build a mini-project**: Start with `a2a_agents/` or `distributed_agents/`
2. **Add intent classification**: Use `31_intent_classification.py`
3. **Add production patterns**: Use `learn/production_agents/`
4. **Add observability**: Set up LangSmith tracing
5. **Deploy to production**: Use LiteLLM proxy for cost control

---

## Questions?

Check the inline documentation in each tutorial file for detailed explanations and code comments.