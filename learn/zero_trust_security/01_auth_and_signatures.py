"""
Zero Trust Security 01 — Signatures, Tokens, AgentCards, Secrets & Audit Log
===========================================================================
Covers layers 1, 2, 6, 7, 8 of the Zero Trust architecture:
  - Canonical HMAC-SHA256 SignedMessage (fixes JSON/dict signing mismatch)
  - Short-lived audience-scoped agent Token issuance & verification
  - Verifiable AgentCard discovery
  - TTL-scoped SecretManager & append-only AuditLog (backed by Redis/InMemoryRedis)

Run: uv run python -m learn.zero_trust_security.01_auth_and_signatures --mock
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, model_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import InMemoryRedis, print_primm_header

SECURITY_JWT_SECRET = os.getenv("SECURITY_JWT_SECRET") or secrets.token_hex(32)

AGENT_REGISTRY: dict[str, dict[str, Any]] = {
    "orchestrator": {
        "id": "orchestrator",
        "name": "Orchestrator Agent",
        "permissions": ["read:triage", "read:rootcause", "read:remediation", "read:runbook", "write:orchestration"],
        "roles": ["admin"],
        "allowed_ips": ["127.0.0.1", "10.0.0.0/8"],
    },
    "triage": {
        "id": "triage",
        "name": "Triage Agent",
        "permissions": ["read:knowledge", "write:triage"],
        "roles": ["analyst"],
        "allowed_ips": ["127.0.0.1"],
    },
    "rootcause": {
        "id": "rootcause",
        "name": "Root Cause Analysis Agent",
        "permissions": ["read:knowledge", "read:incidents", "write:analysis"],
        "roles": ["analyst", "engineer"],
        "allowed_ips": ["127.0.0.1"],
    },
}


class SignedMessage(BaseModel):
    """Message with canonical HMAC-SHA256 signature and replay-protection nonce."""

    payload: dict[str, Any]
    signature: str
    timestamp: float
    agent_id: str
    nonce: str

    @staticmethod
    def compute_hmac(payload: dict[str, Any], timestamp: float, nonce: str) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        signing_input = f"{canonical}|{timestamp:.6f}|{nonce}"
        return hmac.new(
            SECURITY_JWT_SECRET.encode("utf-8"),
            signing_input.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    @model_validator(mode="after")
    def validate_signature(self) -> "SignedMessage":
        expected = self.compute_hmac(self.payload, self.timestamp, self.nonce)
        if not hmac.compare_digest(self.signature, expected):
            raise ValueError("Invalid message signature")
        return self


def sign_message(payload: dict[str, Any], agent_id: str) -> SignedMessage:
    """Sign an inter-agent payload with canonical HMAC-SHA256."""
    nonce = secrets.token_hex(16)
    timestamp = time.time()
    signature = SignedMessage.compute_hmac(payload, timestamp, nonce)
    return SignedMessage(
        payload=payload,
        signature=signature,
        timestamp=timestamp,
        agent_id=agent_id,
        nonce=nonce,
    )


class TokenType(Enum):
    AGENT_TOKEN = "agent"
    API_KEY = "api_key"
    BEARER_TOKEN = "bearer"


@dataclass
class Token:
    token_id: str
    agent_id: str
    issued_at: datetime
    expires_at: datetime
    permissions: list[str]
    audience: str
    scopes: list[str] = field(default_factory=list)

    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) >= self.expires_at

    def has_permission(self, permission: str) -> bool:
        return permission in self.permissions


def generate_agent_token(
    issuer_id: str,
    audience_id: str,
    permissions: list[str],
    ttl_seconds: int = 3600,
) -> Token:
    now = datetime.now(timezone.utc)
    return Token(
        token_id=f"tok_{secrets.token_hex(16)}",
        agent_id=issuer_id,
        issued_at=now,
        expires_at=now + timedelta(seconds=ttl_seconds),
        permissions=permissions,
        audience=audience_id,
        scopes=["agent:call"],
    )


def validate_agent_token(token: Token, expected_audience: str) -> bool:
    if token.is_expired():
        return False
    if token.audience != expected_audience:
        return False
    return token.agent_id in AGENT_REGISTRY


class AgentCard(BaseModel):
    agent_id: str
    name: str
    version: str
    capabilities: list[str]
    skills: list[str]
    signature: str
    public_key: str
    endpoints: dict[str, str]

    @staticmethod
    def sign_fields(agent_id: str, name: str, version: str, capabilities: list[str]) -> str:
        canonical = f"{agent_id}{name}{version}{json.dumps(capabilities, sort_keys=True)}"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def verify(self) -> bool:
        expected = self.sign_fields(self.agent_id, self.name, self.version, self.capabilities)
        return hmac.compare_digest(self.signature, expected)


class SecretManager:
    """Runtime secret storage with TTL rotation & non-leaking access logs."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    def set_secret(self, name: str, value: str, ttl_seconds: int = 3600) -> bool:
        return bool(self._redis.setex(f"secrets:{name}", ttl_seconds, value))

    def get_secret(self, name: str) -> str | None:
        return self._redis.get(f"secrets:{name}")

    def log_secret_access(self, secret_name: str, agent_id: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        self._redis.hset(
            "audit:secret_access",
            ts,
            json.dumps({"secret_name": secret_name, "agent_id": agent_id, "accessed_at": ts}),
        )


class AuditLog:
    """Append-only security event stream."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    def log_event(
        self,
        event_type: str,
        agent_id: str,
        user_id: str,
        resource: str,
        action: str,
        success: bool,
        details: dict[str, Any] | None = None,
    ) -> None:
        event = {
            "event_id": secrets.token_hex(8),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "agent_id": agent_id,
            "user_id": user_id,
            "resource": resource,
            "action": action,
            "success": success,
            "details": details or {},
        }
        self._redis.xadd("audit:events", {"event": json.dumps(event)})

    def get_events(self, agent_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        events = []
        for _, raw in self._redis.xrange("audit:events", count=limit):
            ev = json.loads(raw.get("event", "{}"))
            if agent_id and ev.get("agent_id") != agent_id:
                continue
            events.append(ev)
        return events


def run_demo() -> None:
    msg = sign_message({"query": "INC-1001 root cause"}, "orchestrator")
    print(f"SignedMessage verified HMAC prefix: {msg.signature[:12]}...")

    tok = generate_agent_token("orchestrator", "triage", ["read:knowledge"])
    print(f"Token valid for 'triage': {validate_agent_token(tok, 'triage')}")
    print(f"Token valid for 'billing': {validate_agent_token(tok, 'billing')}")

    caps = ["triage", "classification"]
    valid_card = AgentCard(
        agent_id="triage",
        name="Triage Agent",
        version="1.0.0",
        capabilities=caps,
        skills=["triage"],
        signature=AgentCard.sign_fields("triage", "Triage Agent", "1.0.0", caps),
        public_key="pub_123",
        endpoints={"call": "/api/v1/call"},
    )
    tampered_card = valid_card.model_copy(update={"signature": "tampered"})
    print(f"Valid AgentCard verify():    {valid_card.verify()}")
    print(f"Tampered AgentCard verify(): {tampered_card.verify()}")

    redis_client = InMemoryRedis()
    audit = AuditLog(redis_client)
    audit.log_event("agent_auth", "orchestrator", "system", "triage", "verify", True)
    print(f"AuditLog events recorded:    {len(audit.get_events('orchestrator'))}")


if __name__ == "__main__":
    print_primm_header(
        title="Zero Trust 01 — Message Signing, Tokens, Cards & Audit Log",
        subgoals=[
            "Canonicalize JSON payloads before HMAC-SHA256 signing & verification",
            "Bind tokens to an explicit audience so stolen tokens can't cross agents",
            "Verify AgentCard signatures before routing & log events cleanly",
        ],
        predict_questions=[
            "Why must SignedMessage serialize dicts with sorted JSON keys instead of Python str(dict)?",
            "Why does validate_agent_token(tok, 'billing') return False for a valid 'triage' token?",
        ],
    )
    run_demo()
