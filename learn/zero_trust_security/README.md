# Zero Trust Agent Security (Modular Split)

Replaces the legacy 987-line `30_zero_trust_security.py` monolith with three focused, offline-runnable modules:

1. [01_auth_and_signatures.py](file:///C:/ws/incident-intelligence/learn/zero_trust_security/01_auth_and_signatures.py) — Canonical HMAC-SHA256 `SignedMessage`, audience-scoped `Token`, verifiable `AgentCard`, `SecretManager`, and `AuditLog`.
2. [02_validation_rbac_ratelimit.py](file:///C:/ws/incident-intelligence/learn/zero_trust_security/02_validation_rbac_ratelimit.py) — Injection-safe `QueryInput`, strict `AgentResponse`, `RateLimiter`, and `PermissionChecker` RBAC.
3. [03_secure_client_demo.py](file:///C:/ws/incident-intelligence/learn/zero_trust_security/03_secure_client_demo.py) — `SecureAgentClient` composing all layers end-to-end with `InMemoryRedis`.

```bash
uv run python -m learn.zero_trust_security.01_auth_and_signatures --mock
uv run python -m learn.zero_trust_security.02_validation_rbac_ratelimit --mock
uv run python -m learn.zero_trust_security.03_secure_client_demo --mock
```
