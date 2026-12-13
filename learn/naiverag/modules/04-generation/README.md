# Generation Modules

This folder contains detailed guides for the answer generation component.

## Modules

### 01 - Gemini Integration
- LLM interface (BaseLLM)
- Three core methods (aparse, complete, stream_answer)
- Gemini implementation details
- Configuration and performance optimization

### 02 - Citation Mapping
- Inline citation format (`[n]`)
- Citation extraction and mapping
- Source cards display
- Citation validation and grounding

### 03 - Streaming Responses
- Server-Sent Events (SSE) format
- Frontend integration
- Performance benefits
- Error handling and monitoring

## Learning Path

1. Start with **Gemini Integration** to understand answer generation
2. Learn **Citation Mapping** for transparency and verification
3. Master **Streaming** for responsive user experience

## Key Concepts

| Concept | Purpose |
|---------|---------|
| Structured Output | Pydantic validation for pipeline steps |
| Streaming | SSE for real-time responses |
| Citations | Inline `[n]` markers for source tracking |
| Grounding | Verification that answers come from documents |

## Best Practices

- Use `aparse` for all pipeline steps (query planning, HyDE, etc.)
- Always send meta event first in streaming
- Map citations to sources for transparency
- Handle refusals gracefully in streaming