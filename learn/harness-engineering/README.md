# Harness Engineering Learning Path

This curriculum covers building production-grade, reliable AI agent systems.

## Curriculum Structure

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

1. Start with `01-frameworks.md` to understand available tools
2. Move to `02-reliability-patterns.md` to learn core patterns
3. Study `03-production-failures.md` to understand real-world issues
4. Complete `examples/` to build hands-on experience

## Prerequisites

- Basic understanding of AI agents and LLMs
- Familiarity with Python or JavaScript
- Knowledge of REST APIs and HTTP

## Getting Started

```bash
# Read the frameworks overview
cat 01-frameworks.md

# Then move to reliability patterns
cat 02-reliability-patterns.md
```