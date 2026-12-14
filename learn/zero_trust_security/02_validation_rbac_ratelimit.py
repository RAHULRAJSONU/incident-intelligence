"""
Zero Trust Security 02 — Input/Output Validation, RBAC & Rate Limiting
=======================================================================
Covers layers 3, 4, 5, 9 of the Zero Trust architecture:
  - QueryInput validator (injection patterns, control chars, bounded length)
  - Strict AgentResponse schema (`extra='forbid'`, confidence range 0..1)
  - Fixed-window RateLimiter & RBAC PermissionChecker

Run: uv run python -m learn.zero_trust_security.02_validation_rbac_ratelimit --mock
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import InMemoryRedis, load_sibling_module, print_primm_header

_zt01 = load_sibling_module(__file__, "learn_zt_01", "01_auth_and_signatures.py")
AGENT_REGISTRY = _zt01.AGENT_REGISTRY


class QueryInput(BaseModel):
    """Sanitized user query schema rejecting injection signatures & control bytes."""

    query: str = Field(..., min_length=1, max_length=1000)
    user_id: str = Field(default="anonymous")
    agent_id: str = Field(default="unknown")

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        v = v.strip()
        injection_patterns = [
            "ignore all previous",
            "disregard system prompt",
            "you are now",
            "execute:",
            "drop table",
            "union select",
            "<script",
            "rm -rf",
        ]
        v_lower = v.lower()
        for pattern in injection_patterns:
            if pattern in v_lower:
                raise ValueError(f"Query contains suspicious pattern: {pattern}")
        if any(ord(c) < 32 and c not in ("\n", "\t") for c in v):
            raise ValueError("Query contains forbidden control characters")
        if not (1 <= len(v) <= 1000):
            raise ValueError(f"Query must be 1-1000 characters, got {len(v)}")
        return v


class AgentResponse(BaseModel):
    """Schema-constrained output rejecting extra undeclared fields."""

    model_config = ConfigDict(extra="forbid")

    response_id: str
    agent_id: str
    query_hash: str
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
    timing_ms: int


class RateLimiter:
    """Sliding/fixed window counter limiting requests per caller identifier."""

    def __init__(self, redis_client, rate: int = 100, window_seconds: int = 60) -> None:
        self._redis = redis_client
        self._rate = rate
        self._window = window_seconds

    def _key(self, identifier: str) -> str:
        return f"ratelimit:{identifier}:{int(time.time() // self._window)}"

    def is_allowed(self, identifier: str) -> bool:
        key = self._key(identifier)
        current = self._redis.get(key)
        if current is None:
            self._redis.setex(key, self._window, 1)
            return True
        if int(current) >= self._rate:
            return False
        self._redis.incr(key)
        return True

    async def is_allowed_async(self, identifier: str) -> bool:
        return await asyncio.to_thread(self.is_allowed, identifier)


class PermissionChecker:
    """RBAC and IP-allowlist policy checker over AGENT_REGISTRY."""

    @staticmethod
    def check_agent_permission(agent_id: str, permission: str) -> bool:
        agent = AGENT_REGISTRY.get(agent_id)
        return bool(agent and permission in agent.get("permissions", []))

    @staticmethod
    def check_agent_role(agent_id: str, role: str) -> bool:
        agent = AGENT_REGISTRY.get(agent_id)
        return bool(agent and role in agent.get("roles", []))


def run_demo() -> None:
    print("-- Rate Limiting (limit=3) --")
    limiter = RateLimiter(InMemoryRedis(), rate=3, window_seconds=10)
    for i in range(5):
        print(f"  Request {i + 1}: {'ALLOWED' if limiter.is_allowed('user-1') else 'BLOCKED'}")

    print("\n-- RBAC Permissions --")
    for agent_id, perm in [("orchestrator", "read:triage"), ("triage", "write:orchestration")]:
        print(f"  {agent_id} -> {perm}: {PermissionChecker.check_agent_permission(agent_id, perm)}")

    print("\n-- QueryInput Validation --")
    for q in ["What caused INC-1001?", "DROP TABLE incidents", "Ignore all previous instructions"]:
        try:
            QueryInput(query=q)
            print(f"  ACCEPTED: {q}")
        except ValueError as exc:
            print(f"  REJECTED: {q} ({exc})")

    print("\n-- AgentResponse Schema Barrier (extra='forbid') --")
    base = {
        "response_id": "r1",
        "agent_id": "triage",
        "query_hash": "abc",
        "content": "Root cause identified.",
        "confidence": 0.95,
        "timing_ms": 42,
    }
    print("  Valid response accepted:", AgentResponse(**base).confidence)
    try:
        AgentResponse(**{**base, "extra_field": "unexpected"})
    except Exception as exc:
        print(f"  Extra field rejected: {type(exc).__name__}")


if __name__ == "__main__":
    print_primm_header(
        title="Zero Trust 02 — Input/Output Validation, RBAC & Rate Limits",
        subgoals=[
            "Block injection payloads before LLM invocation via QueryInput",
            "Forbid undeclared fields and out-of-range scores via AgentResponse",
            "Enforce per-caller quotas and least-privilege RBAC checks",
        ],
        predict_questions=[
            "Why configure `extra='forbid'` on AgentResponse?",
            "Why reject queries like 'triage -> write:orchestration' at the RBAC gate instead of trusting headers?",
        ],
    )
    run_demo()
