# Learn — AI Agent Development Tutorials

This directory contains **standalone Python tutorials** demonstrating core concepts for building AI agent systems, integrated with the main `incident-intelligence` project.

## Overview

The `learn/` folder contains **29+ interactive Python files** covering:

- Prompt engineering patterns
- LLM orchestration with LangChain/LangGraph
- RAG architectures (vector search, hybrid search, ontology-enhanced)
- Agent patterns (ReACT, ReWOO, multi-agent)
- Production patterns (resiliency, security, observability)
- Cost optimization (token budgets, virtual keys, model tiering)
- Memory systems (session, semantic, episodic, procedural)
- Evaluation metrics and testing

## Structure

```
learn/
├── 02_prompts.py                          # Prompt engineering patterns
├── 05_vectors.py                          # Vector embeddings
├── 06_structured_output.py               # Pydantic model outputs
├── 08_agent_tools.py                      # Tool calling
├── 09_langgraph.py                        # LangGraph state machines
├── 09_lcel.py                             # LangChain Expression Language
├── 10_agentic_chatbot.py                  # Multi-turn chat agents
├── 11_mcp_server.py                       # Model Context Protocol
├── 14_react_rewoo.py                      # ReACT vs ReWOO comparison
├── 15_evals.py                            # RAG evaluation metrics
├── 17_security.py                         # Security patterns
├── 18_token_budget.py                     # Token budget enforcement
├── 19_multi_llm.py                        # Multi-model routing
├── 20_resiliency.py                       # Resiliency patterns
├── 21_litellm_proxy.py                    # LiteLLM proxy setup
├── 22_observability.py                    # LangSmith/OTel tracing
├── 23_conditional_llm_routing.py         # Smart model routing
├── 24_virtual_keys.py                     # Virtual key management
├── 25_rag_evals_and_optimization.py      # RAG optimization
├── 26_multi_agent_communication.py       # Multi-agent coordination
├── 27_rag_architectures.py               # RAG architecture comparison
├── 28_production_agents.py               # Production agent patterns
├── 29_memory_system.py                   # Memory system patterns
├── 30_zero_trust_security.py            # Zero trust patterns
├── 31_intent_classification.py          # Query intent routing
├── 32_hybrid_search_bm25_rerank.py      # Hybrid search with BM25
├── a2a_agents/                          # Agent-to-Agent protocol
├── distributed_agents/                  # Distributed agent patterns
├── harness-engineering/                 # Production reliability
├── ontology/                            # Knowledge graph/ontology
└── system_design/                       # System design patterns
```

## How to Use These Tutorials

### Prerequisites

```bash
# Install dependencies
uv sync

# Set up environment (copy .env.example to .env)
cp .env.example .env
```

### Running Tutorials

```bash
# Run a specific tutorial
uv run python learn/02_prompts.py

# Run with verbose output
uv run python -u learn/05_vectors.py

# Run a subdirectory example
uv run python learn/a2a_agents/run_all.py
```

### Learning Path

1. **Core Concepts** (Week 1)
   - `02_prompts.py` — Prompt engineering
   - `05_vectors.py` — Vector embeddings
   - `06_structured_output.py` — Pydantic outputs
   - `09_lcel.py` — LangChain composition

2. **Agent Patterns** (Week 2)
   - `08_agent_tools.py` — Tool calling
   - `09_langgraph.py` — LangGraph state machines
   - `10_agentic_chatbot.py` — Multi-turn chat
   - `14_react_rewoo.py` — ReACT vs ReWOO

3. **Production Patterns** (Week 3)
   - `17_security.py` — Security patterns
   - `20_resiliency.py` — Resiliency patterns
   - `22_observability.py` — Observability
   - `24_virtual_keys.py` — Cost control

4. **Advanced Topics** (Week 4+)
   - `27_rag_architectures.py` — RAG variants
   - `28_production_agents.py` — Production agents
   - `31_intent_classification.py` — Query routing
   - `ontology/` — Knowledge graphs

## Integration with Main Project

Each tutorial is **standalone** and can be run independently. They reference patterns and code from `src/incident_intelligence/` but don't require the full app to be running.

**Example**: `31_intent_classification.py` demonstrates intent routing for query classification. It imports from `src/incident_intelligence/intent/` but runs as a standalone script.

## Related Documentation

- `README.md` — Main project overview
- `INTERVIEW_PREP.md` — 18 production scenarios with code references
- `learn/harness-engineering/README.md` — Reliability patterns
- `learn/ontology/README.md` — Knowledge graph tutorials
- `learn/system_design/README.md` — System design patterns

## Questions?

Each tutorial file includes inline documentation and code comments explaining the concepts and implementation details.
