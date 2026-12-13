# Section 1: Harness Engineering Frameworks

## Overview

A harness engineering framework is the infrastructure that sits "around" AI agents to make them production-ready. It provides:

- **Orchestration**: Coordinating multiple agents, tools, and workflows
- **Observability**: Logging, metrics, tracing agent decisions
- **Reliability**: Retry logic, fallback strategies, circuit breakers
- **Resource Management**: Token optimization, memory management, cost control

## Framework Comparison

### Microsoft Agent Framework (MAF)
**Status**: Production-ready (successor to archived AutoGen)

**Key Strengths**:
- Enterprise-grade with stable APIs
- A2A (Agent-to-Agent) and MCP (Model Context Protocol) standards
- Multi-provider model support
- Cross-runtime interoperability

**Best For**: Enterprise production systems requiring long-term support

**Example Use Case**: Multi-agent customer service orchestration with formal agent contracts

---

### LangChain/LangGraph
**Status**: Active development

**Key Strengths**:
- Rich ecosystem with LangSmith observability
- Deep Agents package for advanced agent patterns
- LangGraph for low-level orchestration
- Rapid prototyping to production path

**Best For**: Rapid prototyping scaling to production

**Example Use Case**: Complex multi-step agent workflows with detailed tracing

---

### LlamaIndex
**Status**: Focused on document processing (LlamaParse)

**Key Strengths**:
- Document processing expertise (LlamaParse)
- RAG-first approach
- Over 300 integration packages
- Split, Extract, Index, Agents workflows

**Best For**: Document-heavy agent workflows (contracts, reports, research)

**Example Use Case**: Processing 130+ document formats with structured extraction

---

### Haystack
**Status**: Active development

**Key Strengths**:
- Explicit context engineering controls
- Lifecycle hooks for guardrails
- Hayhooks for deployment
- Modular pipeline design
- Async streaming support

**Best For**: Production RAG and complex agents with explicit control

**Example Use Case**: Customizable agent pipelines with step-by-step observability

---

## Choosing the Right Framework

| Factor | Recommended Framework |
|--------|----------------------|
| Enterprise production with support | Microsoft Agent Framework |
| Rapid prototyping to production | LangChain |
| Document processing focus | LlamaIndex |
| Explicit context control | Haystack |
| Multi-agent orchestration | Microsoft Agent Framework / LangGraph |
| Cost optimization | Haystack / LangChain |

---

## Next Steps

Go to `02-reliability-patterns.md` to learn about production reliability patterns.