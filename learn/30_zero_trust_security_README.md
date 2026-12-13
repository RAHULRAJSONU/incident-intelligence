# Zero Trust Agent Security

This module implements a **Zero Trust security model** for agent systems following the principle: **"Never trust, always verify"**.

## Zero Trust Principles Applied

| Principle | Implementation |
|-----------|----------------|
| **Verify explicitly** | Agent authentication, message signing, token validation |
| **Least privilege** | Fine-grained permissions per agent |
| **Assume breach** | Rate limiting, audit logging, input/output validation |
| **Micro-segmentation** | Agent isolation, scope-limited tokens |
| **Continuous verification** | Short-lived tokens, real-time validation |

## Security Layers

### 1. Authentication (Agent-to-Agent)

**Token System:**
- Short-lived tokens (1 hour default TTL)
- Issued per agent with explicit permissions
- Audience restriction (tokens only work for intended recipients)

```python
token = generate_agent_token(
    issuer_id="orchestrator",
    audience_id="triage",
    permissions=["read:knowledge"],
)
```

**Message Signing:**
- All inter-agent messages cryptographically signed
- Replay protection with nonce
- Timestamp validation

### 2. Authorization (RBAC)

**Permission Schema:**
```python
permissions = [
    "read:triage",        # Read triage agent data
    "read:knowledge",     # Read knowledge base
    "write:orchestration", # Write orchestration state
]
```

**Permission Checker:**
```python
PermissionChecker.check_agent_permission(
    agent_id="triage",
    permission="read:knowledge",
)
```

### 3. Input Validation

**Query Validation:**
```python
class QueryInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    user_id: str = Field(default="anonymous")
```

**Security Checks:**
- Length limits (prevent DoS)
- Injection pattern detection (SQL, XSS, prompt injection)
- Character whitelist
- Sanitization before processing

### 4. Output Validation

**Response Schema:**
```python
class AgentResponse(BaseModel):
    response_id: str
    agent_id: str
    query_hash: str
    content: str
    confidence: float = Field(ge=0.0, le=1.0)  # Validated range
    sources: list[str]
    timing_ms: int
    
    class Config:
        extra = 'forbid'  # Reject unknown fields
```

### 5. Rate Limiting

**Token Bucket Algorithm:**
- Per-agent rate limits
- Prevents token theft/abuse
- Protects LLM APIs from DoS

```python
limiter = RateLimiter(
    redis_client=redis,
    rate=100,  # requests per window
    window_seconds=60,
)
```

### 6. Agent Card Verification

**Secure Discovery:**
- Agent cards cryptographically verified
- Public key verification
- Prevents impersonation attacks

```python
card = discover_agent("http://localhost:9101")
if not card.verify():
    raise SecurityError("Invalid agent card")
```

### 7. Secret Management

**Zero Trust Secrets:**
- Secrets stored in Redis (never in source)
- TTL-based automatic rotation
- Access audited (never the secret itself)

```python
secret_manager = SecretManager(redis_client)
api_key = secret_manager.get_secret("GROQ_API_KEY")
```

### 8. Audit Logging

**Security Events:**
```python
audit_log = AuditLog(redis_client)

audit_log.log_event(
    event_type="agent_call",
    agent_id="orchestrator",
    user_id="system",
    resource="triage",
    action="call",
    success=True,
    details={"endpoint": "/api/v1/call"},
)
```

**Auditable Events:**
- Agent authentication
- Rate limit violations
- Permission denials
- Input validation failures
- Output validation failures

## Integration Examples

### Secure Agent Client

```python
from learn.30_zero_trust_security import (
    SecureAgentClient, RateLimiter, AuditLog
)

client = SecureAgentClient(
    agent_id="orchestrator",
    redis_client=redis,
    rate_limiter=RateLimiter(redis),
    audit_log=AuditLog(redis),
)

# Securely call another agent
result = await client.call_agent(
    target_agent="triage",
    endpoint="/api/v1/call",
    payload={"query": "What caused INC-1001?"},
    permissions_required=["read:knowledge"],
)
```

### Decorators for FastAPI Endpoints

```python
from fastapi import FastAPI, Request
from learn.30_zero_trust_security import require_auth, require_permission

app = FastAPI()

@app.post("/query")
@require_auth
@require_permission("read:knowledge")
async def query_endpoint(request: Request, query: str):
    # Authenticated and authorized request
    return {"response": process_query(query)}
```

### Input Validation Middleware

```python
@app.post("/api/v1/call")
async def handle_call(request_data: QueryInput):
    # Automatically validated by Pydantic
    return process_query(request_data.query)
```

## Security Event Types

| Event Type | Description | Audit Field |
|------------|-------------|-------------|
| `agent_auth` | Agent authentication attempt | success, method |
| `rate_limit_exceeded` | Rate limit hit | agent_id, endpoint |
| `permission_denied` | Permission check failed | permission, resource |
| `input_validation_failed` | Invalid input received | reason, input_hash |
| `output_validation_failed` | Invalid response received | agent_id, schema_errors |
| `agent_call` | Inter-agent communication | target, endpoint |
| `secret_access` | Secret retrieval | secret_name, agent_id |

## Configuration

```bash
# Environment variables
SECURITY_JWT_SECRET=your-secret-key-here  # For token signing
REDIS_API_HOST=localhost                  # For rate limiting & secrets
REDIS_API_PORT=6379
REDIS_API_KEY=your-redis-password
```

## Deployment Checklist

- [ ] Set `SECURITY_JWT_SECRET` to a strong random key
- [ ] Configure Redis connection for production
- [ ] Enable TLS for Redis if on cloud
- [ ] Set up audit log retention policy
- [ ] Configure rate limits per agent (default: 100 req/min)
- [ ] Enable agent card verification in discovery
- [ ] Set up secret rotation schedule (recommended: 24h TTL)
- [ ] Configure alerting for security events (rate limit, auth failures)

## Security Best Practices

1. **Always validate inputs** - Never trust user queries
2. **Validate outputs** - Schema-bound responses prevent LLM jailbreaks
3. **Use short-lived tokens** - 1 hour max TTL for agent tokens
4. **Rate limit everything** - Prevents DoS and token abuse
5. **Sign all messages** - Detect tampering and replay attacks
6. **Audit security events** - Build forensic capability
7. **Rotate secrets** - Automatic TTL-based rotation
8. **Verify agent cards** - Never trust unknown agents
9. **Scope permissions** - Least privilege for each agent
10. **Isolate agents** - Each agent has separate secret scope

## Files

| File | Purpose |
|------|---------|
| `30_zero_trust_security.py` | Complete implementation (~700 lines) |
| `30_zero_trust_security_README.md` | This documentation |

## Comparison with Current Security

| Feature | Before | After (Zero Trust) |
|---------|--------|-------------------|
| Agent Auth | None | Token-based with permissions |
| Input Validation | None | Schema-bound, injection detection |
| Output Validation | None | Schema-bound Pydantic models |
| Rate Limiting | None | Per-agent, configurable |
| Audit Logging | None | All security events logged |
| Agent Discovery | Plain HTTP | Verified with signed cards |
| Secret Management | Hardcoded | Redis with TTL rotation |
| Message Integrity | None | HMAC signatures |

## Next Steps

1. **Add to existing agents** - Wrap agent endpoints with `@require_auth`
2. **Enable audit logging** - Log all `agent_call` events
3. **Configure rate limits** - Adjust per agent based on LLM costs
4. **Set up alerting** - PagerDuty/Slack alerts for security events
5. **Agent card signing** - Implement proper cryptographic signatures
