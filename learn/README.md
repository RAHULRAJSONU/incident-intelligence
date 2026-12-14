# Learn — AI Agent & RAG Engineering Curriculum

A structured, active-learning curriculum built around the **Incident Intelligence** SRE domain (`INC-1001`, `RB-2001`, `ADR-3002`, `PRD-4001`) and grounded in evidence-based learning principles (**PRIMM**, **Subgoal Labeling**, **Productive Failure**, **Interleaved Drills**, and **Spaced Retrieval**).

## Quick Setup & Offline Mode

```bash
# Core + optional learning extras (fastmcp, pyjwt, redis, requests)
uv sync --extra learn

# Run curriculum verification tests (fast, offline, deterministic)
uv run pytest learn/tests/ learn/harness-engineering/examples/ -v

# Scripts using learn/_common.py support offline mock mode automatically
# when GROQ_API_KEY is unset, or explicitly via --mock:
uv run python learn/02_prompts.py --mock
```

---

## Canonical 5-Stage Learning Path

Follow this sequence rather than the legacy script numbering:

### Stage 1: Foundations (Prompting, Vectors, LCEL)
- **Active Lab:** [exercises/ex05_prompts_and_structured_output.py](file:///C:/ws/incident-intelligence/learn/exercises/ex05_prompts_and_structured_output.py) — Strict grounding, Pydantic schemas, citation checks
- [02_prompts.py](file:///C:/ws/incident-intelligence/learn/02_prompts.py) — System prompts, few-shot, strict negative constraints (`--mock` supported)
- [05_vectors.py](file:///C:/ws/incident-intelligence/learn/05_vectors.py) — Embeddings, cosine similarity, PCA (`--mock` supported, no HuggingFace download needed)
- [06_structured_output.py](file:///C:/ws/incident-intelligence/learn/06_structured_output.py) — Pydantic schema enforcement
- [09_lcel.py](file:///C:/ws/incident-intelligence/learn/09_lcel.py) — LangChain Expression Language (`|`, `RunnableParallel`)

### Stage 2: Retrieval, Knowledge Graphs & Evaluation
- **Active Lab:** [exercises/ex01_hybrid_search_rrf_mmr.py](file:///C:/ws/incident-intelligence/learn/exercises/ex01_hybrid_search_rrf_mmr.py) — RRF fusion, MMR diversity, abstention gate
- **Active Lab:** [exercises/ex03_intent_and_kg_routing.py](file:///C:/ws/incident-intelligence/learn/exercises/ex03_intent_and_kg_routing.py) — Intent routing + 2-hop KG traversal on `documents.json`
- **Active Lab:** [exercises/ex04_rag_evals_and_transfer.py](file:///C:/ws/incident-intelligence/learn/exercises/ex04_rag_evals_and_transfer.py) — Precision@K, Recall@K, MRR, nDCG@K + `src/` transfer
- Reference scripts: [31_intent_classification.py](file:///C:/ws/incident-intelligence/learn/31_intent_classification.py), [32_hybrid_search_bm25_rerank.py](file:///C:/ws/incident-intelligence/learn/32_hybrid_search_bm25_rerank.py), [15_evals.py](file:///C:/ws/incident-intelligence/learn/15_evals.py), [25_rag_evals_and_optimization.py](file:///C:/ws/incident-intelligence/learn/25_rag_evals_and_optimization.py), [27_rag_architectures.py](file:///C:/ws/incident-intelligence/learn/27_rag_architectures.py), [ontology/](file:///C:/ws/incident-intelligence/learn/ontology)

### Stage 3: Stateful & Multi-Agent Orchestration
- **Active Lab:** [exercises/ex06_langgraph_and_tools.py](file:///C:/ws/incident-intelligence/learn/exercises/ex06_langgraph_and_tools.py) — Tool allowlists, `Send` fan-out, loop bounds
- [08_agent_tools.py](file:///C:/ws/incident-intelligence/learn/08_agent_tools.py), [09_langgraph.py](file:///C:/ws/incident-intelligence/learn/09_langgraph.py), [10_agentic_chatbot.py](file:///C:/ws/incident-intelligence/learn/10_agentic_chatbot.py), [14_react_rewoo.py](file:///C:/ws/incident-intelligence/learn/14_react_rewoo.py)
- [11_mcp_server.py](file:///C:/ws/incident-intelligence/learn/11_mcp_server.py) — Model Context Protocol (`uv sync --extra learn`)
- [26_multi_agent_communication.py](file:///C:/ws/incident-intelligence/learn/26_multi_agent_communication.py)
- [distributed_agents/](file:///C:/ws/incident-intelligence/learn/distributed_agents) — Single-process LangGraph `StateGraph` + `Send` fan-out
- [a2a_agents/](file:///C:/ws/incident-intelligence/learn/a2a_agents) — Multi-process A2A protocol servers + `AgentCard` discovery

### Stage 4: Production Harness (Reliability, Cost, Memory, Security)
- **Active Lab:** [exercises/ex02_resiliency_and_budgets.py](file:///C:/ws/incident-intelligence/learn/exercises/ex02_resiliency_and_budgets.py) — Backoff+jitter, circuit breaker, history trimming
- **Active Lab:** [exercises/ex07_memory_and_zero_trust.py](file:///C:/ws/incident-intelligence/learn/exercises/ex07_memory_and_zero_trust.py) — Canonical HMAC signing, injection + RBAC gates, tenant memory
- **Active Lab:** [exercises/ex08_production_routing_observability.py](file:///C:/ws/incident-intelligence/learn/exercises/ex08_production_routing_observability.py) — Conditional tier routing, virtual-key RPM/USD budgets, p95 spans
- Reliability & Routing: [18_token_budget.py](file:///C:/ws/incident-intelligence/learn/18_token_budget.py), [19_multi_llm.py](file:///C:/ws/incident-intelligence/learn/19_multi_llm.py), [20_resiliency.py](file:///C:/ws/incident-intelligence/learn/20_resiliency.py), [21_litellm_proxy.py](file:///C:/ws/incident-intelligence/learn/21_litellm_proxy.py), [22_observability.py](file:///C:/ws/incident-intelligence/learn/22_observability.py), [23_conditional_llm_routing.py](file:///C:/ws/incident-intelligence/learn/23_conditional_llm_routing.py), [24_virtual_keys.py](file:///C:/ws/incident-intelligence/learn/24_virtual_keys.py), [production_agents/](file:///C:/ws/incident-intelligence/learn/production_agents/README.md)
- Security & Memory: [17_security.py](file:///C:/ws/incident-intelligence/learn/17_security.py), [memory_system/](file:///C:/ws/incident-intelligence/learn/memory_system/README.md), [zero_trust_security/](file:///C:/ws/incident-intelligence/learn/zero_trust_security/README.md)
- Structured Harness Curriculum: [harness-engineering/](file:///C:/ws/incident-intelligence/learn/harness-engineering)
- Architecture Diagrams & Tradeoffs: [system_design/](file:///C:/ws/incident-intelligence/learn/system_design)

### Stage 5: Retention & Transfer Drills
- **Interleaved Discrimination Drills** (mixed RAG/Agent/Resiliency/Security symptoms):
  ```bash
  uv run python learn/drills/interleaved_diagnostics.py --list
  uv run python learn/drills/interleaved_diagnostics.py
  ```
- **Spaced-Repetition Retrieval CLI** (1d → 3d → 7d → 21d intervals):
  ```bash
  uv run python learn/review.py status
  uv run python learn/review.py due
  uv run python learn/review.py quiz
  ```
- **Interview Scenarios:** [INTERVIEW_PREP.md](file:///C:/ws/incident-intelligence/INTERVIEW_PREP.md)

---

## External Reference Track (`naiverag/`)
> **Note:** [naiverag/](file:///C:/ws/incident-intelligence/learn/naiverag) is a **standalone external reference track** (e-commerce policy domain, `GEMINI_API_KEY` / `rag.cli` examples). Use it as supplemental reading/labs alongside the main Groq + pgvector **Incident Intelligence** track above.

---

## Directory Structure

```
learn/
├── _common.py                     # Shared loaders, MockChatModel (--mock), InMemoryRedis, PRIMM
├── review.py                      # Spaced-repetition retrieval-practice CLI
├── exercises/                     # Faded TODO labs + --check harnesses + solutions.py
├── drills/                        # Interleaved diagnostic scenarios
├── tests/                         # Fast deterministic pytest suite for learn/
├── 02_prompts.py .. 32_*.py       # Topic reference scripts (all support --mock)
├── production_agents/             # Modular split: tracing, budgets, resilience, server
├── memory_system/                 # Modular split: session, procedural, semantic, episodic, orchestrator
├── zero_trust_security/           # Modular split: signatures, tokens, RBAC, rate limits, client
├── a2a_agents/                    # A2A protocol multi-agent system
├── distributed_agents/            # LangGraph multi-agent system
├── harness-engineering/           # Reliability patterns + tested examples
├── naiverag/                      # External Gemini/RAG reference curriculum & runnable lab01-08.py
├── ontology/                      # Knowledge graph & ontology-enhanced RAG
└── system_design/                 # System design guides & Mermaid diagrams
```
