# Harness Engineering Learning Curriculum

## Overview

This curriculum covers building production-grade, reliable AI agent systems based on research-backed production failures and remediation strategies.

## Structure

### 1. Frameworks (`01-frameworks.md`)
Understanding the major harness engineering frameworks:
- Microsoft Agent Framework
- LangChain/LangGraph
- LlamaIndex
- Haystack
- Framework selection criteria

### 2. Reliability Patterns (`02-reliability-patterns.md`)
Core patterns for production reliability:
- Retry with exponential backoff
- Circuit breakers
- Timeout with fallback
- Rate limiting & throttling
- Input validation & sanitization
- Context pruning & summarization
- Graceful degradation
- Common failure modes and remediation

### 3. Production Failure Case Studies (`03-production-failures.md`)
Real-world case studies:
- Infinite loop in agent orchestration
- Circuit breaker not tripping
- Context overflow
- Tool execution without error handling
- Rate limiting ignored
- Hallucination in medical information agent

### 4. Practical Examples (`examples/`)
Hands-on implementations:
- Basic agent with retry logic
- Circuit breaker implementation
- Context pruning example
- Rate limiting example
- Full production agent template

## Learning Path

1. **Start** with `01-frameworks.md` to understand available tools
2. **Move** to `02-reliability-patterns.md` to learn core patterns
3. **Study** `03-production-failures.md` to understand real-world issues
4. **Complete** `examples/` to build hands-on experience

## Prerequisites

- Basic understanding of AI agents and LLMs
- Familiarity with Python or JavaScript
- Knowledge of REST APIs and HTTP

## Getting Started

### 1. Read the frameworks overview

```bash
# Read the curriculum
cat 01-frameworks.md
```

### 2. Complete the hands-on examples

```bash
# Example 1: Retry Logic
cd examples/01-retry-logic
python retry_policy.py
python agent_with_retry.py

# Example 2: Circuit Breaker
cd examples/02-circuit-breaker
python circuit_breaker.py
```

## Success Criteria

After completing this curriculum, you will be able to:

1. **Select the right framework** for your production agent system
2. **Implement reliability patterns** like retry, circuit breakers, and rate limiting
3. **Diagnose common failure modes** in agent systems
4. **Build production-ready agents** with proper observability and error handling
5. **Learn from real-world failures** to avoid common pitfalls

## Next Steps

After completing this curriculum, consider:
- Building your own production agent system
- Contributing to open-source agent frameworks
- Sharing your learnings with the community
- Following emerging research in agent reliability

---

**Questions?** Feel free to ask for clarification or additional examples.