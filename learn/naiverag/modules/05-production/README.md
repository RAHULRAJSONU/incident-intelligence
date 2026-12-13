# Production Modules

This folder contains detailed guides for production deployment and operations.

## Modules

### 01 - Access Control & ACL
- Tenant isolation
- ACL groups
- Principal model
- Search filtering
- API key management
- Security best practices

### 02 - Caching Strategy
- Response caching
- Embedding caching
- Cache keys
- Invalidation
- Redis integration
- Cache statistics

### 03 - Guardrails & Security
- Input validation
- Prompt injection detection
- Context injection detection
- Output scrubbing
- Rate limiting
- System prompt hardening

### 04 - Observability
- Structured logging
- Prometheus metrics
- Audit trails
- Health checks
- Performance monitoring

## Learning Path

1. Start with **Access Control** for multi-tenancy
2. Learn **Caching** for performance optimization
3. Master **Guardrails** for security
4. Understand **Observability** for monitoring

## Key Concepts

| Concept | Purpose |
|---------|---------|
| Tenant Isolation | Separate data between tenants |
| ACL Groups | Fine-grained permissions |
| Response Cache | Store complete answers |
| Prompt Injection | Detect malicious queries |
| Guardrails | Protect against malicious inputs |
| Structured Logging | Debug with request IDs |
| Prometheus Metrics | Monitor performance |

## Best Practices

- Always enable PII redaction in production
- Use SHA-256 for API key storage
- Monitor guardrail block rate
- Include request IDs in all logs
- Cache grounded answers only