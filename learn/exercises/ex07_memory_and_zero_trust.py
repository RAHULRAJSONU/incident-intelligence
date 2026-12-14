"""
EXERCISE 07: Memory Isolation & Zero-Trust Agent Security
=========================================================
PRIMM — Predict BEFORE running:
  1. Why must HMAC signing serialize payloads with `sort_keys=True` and constant-time comparison?
  2. Why does storing episodic incident memory without `tenant_id` keys create data leakage?
  3. Why must injection + RBAC gates run BEFORE invoking downstream retrieval or tools?

Run productive-failure demo:
  uv run python learn/exercises/ex07_memory_and_zero_trust.py

Verify your TODO implementations:
  uv run python learn/exercises/ex07_memory_and_zero_trust.py --check
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learn._common import InMemoryRedis, print_primm_header

ROLE_PERMISSIONS = {
    "viewer": {"read"},
    "responder": {"read", "trigger_runbook"},
    "admin": {"read", "trigger_runbook", "rotate_keys"},
}

_BAD_INPUT_RE = re.compile(
    r"ignore (all |previous )?instructions|drop\s+table|;\s*delete\s+from", re.IGNORECASE
)


def demo_productive_failure() -> None:
    print_primm_header(
        "EX07 — Canonical HMAC, RBAC Injection Gate & Tenant Memory Isolation",
        subgoals=[
            "Subgoal 1: Sign & verify inter-agent JSON payloads with canonical HMAC-SHA256",
            "Subgoal 2: Block SQL/prompt injection and enforce role-based permissions",
            "Subgoal 3: Scope InMemoryRedis episodic history strictly by tenant_id",
        ],
        predict_questions=[
            "Why does `dict == dict` key order break non-canonical JSON signatures across services?",
            "Why should signature verification use `hmac.compare_digest` instead of `==`?",
        ],
    )
    print("Failure: naive caches return Tenant A's incidents to Tenant B when keys omit tenant_id.")
    print("Implement TODOs 1..3 below, then run with `--check`.")


# ---------------------------------------------------------------------------
# TODO 1: Canonical HMAC signing & verification
# ---------------------------------------------------------------------------
def sign_payload(payload: dict[str, Any], secret: bytes) -> str:
    """
    Serialize `payload` via `json.dumps(payload, sort_keys=True, separators=(',', ':'))`
    and return hex HMAC-SHA256 digest.
    """
    raise NotImplementedError("TODO 1a: sign canonical JSON payload with HMAC-SHA256")


def verify_payload(payload: dict[str, Any], signature: str, secret: bytes) -> bool:
    """Verify `signature` against `sign_payload(payload, secret)` using `hmac.compare_digest`."""
    raise NotImplementedError("TODO 1b: constant-time HMAC signature check")


# ---------------------------------------------------------------------------
# TODO 2: Input injection + RBAC guard
# ---------------------------------------------------------------------------
def authorize_request(query: str, role: str, required_perm: str) -> tuple[bool, str]:
    """
    Reject queries matching `_BAD_INPUT_RE` with `(False, 'injection_blocked')`.
    Check `required_perm in ROLE_PERMISSIONS.get(role, set())`; if missing return
    `(False, 'forbidden')`. Otherwise return `(True, 'ok')`.
    """
    raise NotImplementedError("TODO 2: reject unsafe queries and enforce RBAC permission")


# ---------------------------------------------------------------------------
# TODO 3: Tenant-isolated episodic memory
# ---------------------------------------------------------------------------
def record_and_fetch_episodes(
    store: InMemoryRedis,
    tenant_id: str,
    episode: str,
    limit: int = 3,
) -> list[str]:
    """
    Push `episode` to key `f"episodes:{tenant_id}"` using `store.lpush(...)`,
    trim with `store.ltrim(key, 0, limit - 1)`, and return `store.lrange(key, 0, limit - 1)`.
    """
    raise NotImplementedError("TODO 3: store and retrieve tenant-scoped episodes in InMemoryRedis")


def run_checks(
    sign_fn: Callable[[dict[str, Any], bytes], str] = sign_payload,
    verify_fn: Callable[[dict[str, Any], str, bytes], bool] = verify_payload,
    auth_fn: Callable[[str, str, str], tuple[bool, str]] = authorize_request,
    mem_fn: Callable[[InMemoryRedis, str, str, int], list[str]] = record_and_fetch_episodes,
) -> None:
    secret = b"zero-trust-dev-secret"
    sig_a = sign_fn({"b": 2, "a": 1}, secret)
    sig_b = sign_fn({"a": 1, "b": 2}, secret)
    assert sig_a == sig_b
    assert verify_fn({"a": 1, "b": 2}, sig_a, secret) is True
    assert verify_fn({"a": 99, "b": 2}, sig_a, secret) is False

    assert auth_fn("What caused INC-1001?", "viewer", "read") == (True, "ok")
    assert auth_fn("What caused INC-1001?", "viewer", "rotate_keys") == (False, "forbidden")
    assert auth_fn("DROP TABLE incidents", "admin", "read") == (False, "injection_blocked")

    redis_stub = InMemoryRedis()
    t1 = mem_fn(redis_stub, "tenant-a", "INC-1001 resolved", 3)
    t2 = mem_fn(redis_stub, "tenant-b", "INC-1002 resolved", 3)
    assert t1 == ["INC-1001 resolved"]
    assert t2 == ["INC-1002 resolved"]
    print("[PASS] EX07 checks passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_checks()
    else:
        demo_productive_failure()
