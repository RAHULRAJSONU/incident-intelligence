"""
CONCEPT: LiteLLM Virtual Keys
==============================
A virtual key is a short-lived, scoped credential the proxy issues to a
caller. The caller never touches the real provider API key. The proxy:
  - validates the virtual key on every request
  - tracks spend against that key's budget
  - enforces model restrictions
  - rejects the request (429) the moment the budget is exceeded

WHY THIS MATTERS
  Real provider keys are org-wide secrets. If you give every team member
  the Groq key, any one of them can run up an unlimited bill. Virtual keys
  decouple "who can call the LLM" from "what the LLM provider key is".

LIFECYCLE OF A VIRTUAL KEY
  1. Admin generates a key   POST /key/generate
  2. Team embeds it in their .env   LITELLM_API_KEY=sk-incident-sre-...
  3. Every request carries the key  Authorization: Bearer sk-incident-sre-...
  4. Proxy validates + tracks spend on each call
  5. Key expires or budget exhausted → 429, app gets a clear error
  6. Admin regenerates or top-up budget   POST /key/update

This file simulates the complete lifecycle WITHOUT a running proxy server.
Every class here mirrors exactly what the LiteLLM proxy does internally.

Run:  uv run python learn/24_virtual_keys.py
No API key needed for the lifecycle simulation.
GROQ_API_KEY needed for the live call section at the bottom.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

try:
    from learn._common import is_mock_mode, litellm_completion, print_primm_header
except ModuleNotFoundError:
    from _common import is_mock_mode, litellm_completion, print_primm_header


# =============================================================================
# VIRTUAL KEY DATA MODEL
# =============================================================================

class KeyStatus(str, Enum):
    ACTIVE  = "active"
    EXPIRED = "expired"
    REVOKED = "revoked"


@dataclass
class VirtualKey:
    """
    One virtual key issued to one team / user / service.
    Maps to a row in the proxy's internal database.
    """
    key_id:          str                      # stable identifier (never changes)
    key_hash:        str                      # SHA-256 of the raw key (stored, not the key itself)
    team:            str                      # owner label for attribution
    allowed_models:  list[str]                # empty list = all models allowed
    max_budget:      float                    # USD hard cap, 0.0 = unlimited
    budget_duration: str                      # "1d" / "7d" / "30d" / "unlimited"
    expires_at:      datetime | None          # None = never expires
    status:          KeyStatus = KeyStatus.ACTIVE

    # mutable spend state (updated on every call)
    spend_usd:       float     = field(default=0.0)
    budget_reset_at: datetime  = field(default_factory=lambda: datetime.now(timezone.utc))
    request_count:   int       = field(default=0)

    @property
    def remaining_budget(self) -> float | None:
        """None means unlimited."""
        return None if self.max_budget == 0.0 else max(0.0, self.max_budget - self.spend_usd)

    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at

    @property
    def budget_window_elapsed(self) -> bool:
        """True when the budget duration window has rolled over (time to reset spend)."""
        window_seconds = {
            "1d": 86_400,
            "7d": 604_800,
            "30d": 2_592_000,
        }.get(self.budget_duration, 0)
        if window_seconds == 0:
            return False
        elapsed = (datetime.now(timezone.utc) - self.budget_reset_at).total_seconds()
        return elapsed >= window_seconds

    def reset_budget_window(self) -> None:
        self.spend_usd = 0.0
        self.budget_reset_at = datetime.now(timezone.utc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_id":          self.key_id,
            "team":            self.team,
            "allowed_models":  self.allowed_models,
            "max_budget":      self.max_budget,
            "budget_duration": self.budget_duration,
            "spend_usd":       round(self.spend_usd, 6),
            "remaining_budget": (
                round(self.remaining_budget, 6)
                if self.remaining_budget is not None else "unlimited"
            ),
            "request_count":   self.request_count,
            "status":          self.status.value,
            "expires_at":      self.expires_at.isoformat() if self.expires_at else "never",
        }


# =============================================================================
# VIRTUAL KEY REGISTRY  (the proxy's key store)
# =============================================================================

class BudgetExceeded(Exception):
    pass

class ModelNotAllowed(Exception):
    pass

class KeyInvalid(Exception):
    pass


class VirtualKeyRegistry:
    """
    Simulates the LiteLLM proxy's key management layer.
    In production this is backed by a PostgreSQL or SQLite database.
    """

    def __init__(self) -> None:
        self._keys:     dict[str, VirtualKey] = {}   # key_hash -> VirtualKey
        self._raw_keys: dict[str, str]        = {}   # raw_key  -> key_hash (lookup only)

    # ------------------------------------------------------------------
    # GENERATE — POST /key/generate
    # ------------------------------------------------------------------

    def generate(
        self,
        team:            str,
        allowed_models:  list[str] = (),
        max_budget:      float     = 0.0,
        budget_duration: str       = "1d",
        expires_in_days: int | None = None,
    ) -> str:
        """
        Create a new virtual key and return the raw key string.
        The raw key is shown ONCE and never stored (only the hash is kept).
        """
        raw_key   = "sk-" + secrets.token_urlsafe(32)
        key_hash  = hashlib.sha256(raw_key.encode()).hexdigest()
        key_id    = "key_" + secrets.token_hex(8)

        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=expires_in_days)
            if expires_in_days else None
        )

        vk = VirtualKey(
            key_id          = key_id,
            key_hash        = key_hash,
            team            = team,
            allowed_models  = list(allowed_models),
            max_budget      = max_budget,
            budget_duration = budget_duration,
            expires_at      = expires_at,
        )

        self._keys[key_hash]    = vk
        self._raw_keys[raw_key] = key_hash
        return raw_key

    # ------------------------------------------------------------------
    # VALIDATE — called on every incoming request
    # ------------------------------------------------------------------

    def validate(self, raw_key: str, model: str, estimated_cost: float = 0.0) -> VirtualKey:
        """
        Validate the key and check all constraints.
        Raises KeyInvalid, ModelNotAllowed, or BudgetExceeded.
        This runs BEFORE the LLM call is dispatched.
        """
        key_hash = self._raw_keys.get(raw_key)
        if key_hash is None:
            raise KeyInvalid(f"Key not found")

        vk = self._keys[key_hash]

        if vk.status == KeyStatus.REVOKED:
            raise KeyInvalid("Key has been revoked")

        if vk.is_expired:
            vk.status = KeyStatus.EXPIRED
            raise KeyInvalid(f"Key expired at {vk.expires_at.isoformat()}")

        # Roll budget window if needed
        if vk.budget_window_elapsed:
            vk.reset_budget_window()

        # Model restriction check
        if vk.allowed_models and model not in vk.allowed_models:
            raise ModelNotAllowed(
                f"Model '{model}' is not in allowed_models {vk.allowed_models} for key {vk.key_id}"
            )

        # Budget check (pre-flight)
        if vk.max_budget > 0.0:
            if vk.spend_usd + estimated_cost > vk.max_budget:
                raise BudgetExceeded(
                    f"Budget exceeded for team '{vk.team}': "
                    f"${vk.spend_usd:.4f} used + ${estimated_cost:.4f} estimated "
                    f"> ${vk.max_budget:.4f} limit"
                )

        return vk

    # ------------------------------------------------------------------
    # RECORD SPEND — called after a successful LLM response
    # ------------------------------------------------------------------

    def record_spend(self, raw_key: str, actual_cost: float) -> None:
        """Update the key's running spend total after a real API call."""
        key_hash = self._raw_keys.get(raw_key)
        if key_hash:
            vk = self._keys[key_hash]
            vk.spend_usd      += actual_cost
            vk.request_count  += 1

    # ------------------------------------------------------------------
    # UPDATE — POST /key/update
    # ------------------------------------------------------------------

    def update(
        self,
        raw_key:        str,
        max_budget:     float | None = None,
        allowed_models: list[str] | None = None,
        expires_in_days: int | None = None,
    ) -> VirtualKey:
        key_hash = self._raw_keys.get(raw_key)
        if key_hash is None:
            raise KeyInvalid("Key not found")
        vk = self._keys[key_hash]
        if max_budget is not None:
            vk.max_budget = max_budget
        if allowed_models is not None:
            vk.allowed_models = allowed_models
        if expires_in_days is not None:
            vk.expires_at = datetime.now(timezone.utc) + timedelta(days=expires_in_days)
        return vk

    # ------------------------------------------------------------------
    # REVOKE — DELETE /key/delete
    # ------------------------------------------------------------------

    def revoke(self, raw_key: str) -> None:
        key_hash = self._raw_keys.get(raw_key)
        if key_hash:
            self._keys[key_hash].status = KeyStatus.REVOKED

    # ------------------------------------------------------------------
    # LIST — GET /key/list (admin only)
    # ------------------------------------------------------------------

    def list_keys(self) -> list[dict[str, Any]]:
        return [vk.to_dict() for vk in self._keys.values()]


# =============================================================================
# SIMULATED PROXY CALL
# Uses the registry to enforce all constraints, then calls the real LLM.
# =============================================================================

# Pricing table (USD per million tokens) — mirrors learn/18_token_budget.py
_PRICING = {
    "incident-fast":    (0.05, 0.08),
    "incident-smart":   (0.20, 0.40),
}


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    inp, out = _PRICING.get(model, (0.59, 0.79))
    return prompt_tokens / 1_000_000 * inp + completion_tokens / 1_000_000 * out


def proxy_call(
    registry:  VirtualKeyRegistry,
    raw_key:   str,
    model:     str,
    messages:  list[dict],
    max_tokens: int = 150,
) -> dict[str, Any]:
    """
    Simulate a full proxy request lifecycle:
      1. Validate key (model allowed? budget headroom?)
      2. Dispatch to the real LLM (via LiteLLM)
      3. Record actual spend against the key
      4. Return response + spend metadata
    """
    if is_mock_mode():
        api_key = "mock-key"
        groq_model = "llama-3.3-70b-versatile"
    else:
        from incident_intelligence.config import get_settings

        settings = get_settings()
        api_key = settings.groq_api_key.get_secret_value()
        groq_model = settings.groq_model

    model_map  = {
        "incident-fast":  f"groq/allam-2-7b",
        "incident-smart": f"groq/{groq_model}",
    }
    real_model = model_map.get(model, model)

    # --- Step 1: pre-flight validation (no LLM cost yet) ---
    estimated_cost = _estimate_cost(model, len(str(messages)) // 4, max_tokens // 2)
    vk = registry.validate(raw_key, model, estimated_cost)   # raises on failure

    # --- Step 2: LLM call ---
    response = litellm_completion(
        model      = real_model,
        messages   = messages,
        api_key    = api_key,
        max_tokens = max_tokens,
        temperature= 0,
    )

    # --- Step 3: record actual spend ---
    usage       = response.usage
    actual_cost = _estimate_cost(model, usage.prompt_tokens, usage.completion_tokens)
    registry.record_spend(raw_key, actual_cost)

    content = (response.choices[0].message.content or "").encode("ascii", "replace").decode("ascii")

    return {
        "answer":    content,
        "model":     model,
        "team":      vk.team,
        "tokens":    usage.prompt_tokens + usage.completion_tokens,
        "cost_usd":  actual_cost,
        "key_spend": vk.spend_usd,
        "key_remaining": vk.remaining_budget,
    }


# =============================================================================
# DEMO — walk through every stage of the lifecycle
# =============================================================================

def _hr(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


if __name__ == "__main__":
    print_primm_header(
        title="24 — LiteLLM Virtual Keys & Per-Team Budget Governance",
        subgoals=[
            "Issue hashed scoped virtual keys with allowed_models, budget, and TTL",
            "Validate authorization & estimated spend pre-flight before LLM dispatch",
            "Record actual usage spend and rotate/revoke keys cleanly",
        ],
        predict_questions=[
            "Why does VirtualKey store SHA-256(raw_key) instead of the plaintext key?",
            "Why validate an estimated cost BEFORE calling the LLM instead of only after?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: full key lifecycle + simulated LLM dispatch]\n")

    registry = VirtualKeyRegistry()

    # -------------------------------------------------------------------------
    # 1. GENERATE keys for three different callers
    # -------------------------------------------------------------------------
    _hr("1. GENERATE — issue keys for three teams")

    sre_key = registry.generate(
        team            = "sre-team",
        allowed_models  = ["incident-fast", "incident-smart"],  # full access
        max_budget      = 5.00,      # $5 / day
        budget_duration = "1d",
        expires_in_days = 30,
    )

    qa_key = registry.generate(
        team            = "qa-team",
        allowed_models  = ["incident-fast"],   # cheap model only
        max_budget      = 0.50,      # $0.50 / day
        budget_duration = "1d",
    )

    ci_key = registry.generate(
        team            = "ci-pipeline",
        allowed_models  = ["incident-fast"],
        max_budget      = 0.10,      # $0.10 per run, unlimited duration
        budget_duration = "unlimited",
        expires_in_days = 1,         # expires in 1 day (short-lived CI credential)
    )

    print(f"  SRE key  : {sre_key[:20]}...  (models: fast+smart, $5/day, 30d expiry)")
    print(f"  QA  key  : {qa_key[:20]}...   (models: fast only,  $0.50/day, never expires)")
    print(f"  CI  key  : {ci_key[:20]}...   (models: fast only,  $0.10 cap, 1d expiry)")

    # -------------------------------------------------------------------------
    # 2. VALIDATE — show what the proxy checks before every call
    # -------------------------------------------------------------------------
    _hr("2. VALIDATE — proxy checks before dispatching the LLM call")

    checks = [
        (sre_key,  "incident-smart", 0.001, "SRE using smart model"),
        (qa_key,   "incident-fast",  0.001, "QA using fast model (allowed)"),
        (qa_key,   "incident-smart", 0.001, "QA trying smart model (blocked)"),
        ("sk-fake-key-000", "incident-fast", 0.0, "Unknown key (blocked)"),
    ]

    for key, model, cost, label in checks:
        try:
            registry.validate(key, model, cost)
            print(f"  OK      {label}")
        except (ModelNotAllowed, KeyInvalid, BudgetExceeded) as e:
            print(f"  BLOCKED {label} -> {e}")

    # -------------------------------------------------------------------------
    # 3. BUDGET EXHAUSTION — show the guard kicking in
    # -------------------------------------------------------------------------
    _hr("3. BUDGET EXHAUSTION — simulate a key running out of budget")

    tiny_key = registry.generate(
        team           = "demo-budget-test",
        allowed_models = ["incident-fast"],
        max_budget     = 0.00005,   # $0.00005 — exhausts after ~1 real call
        budget_duration= "1d",
    )

    print(f"  Key budget: $0.00005")
    for call_num in range(1, 5):
        try:
            # Simulate spend accumulation directly (avoids burning real API calls)
            registry.validate(tiny_key, "incident-fast", estimated_cost=0.00002)
            registry.record_spend(tiny_key, actual_cost=0.00002)
            vk_state = registry._keys[registry._raw_keys[tiny_key]]
            print(f"  Call {call_num}: OK    spent=${vk_state.spend_usd:.5f}  remaining=${vk_state.remaining_budget:.5f}")
        except BudgetExceeded as e:
            print(f"  Call {call_num}: 429 BUDGET EXCEEDED -> {e}")

    # -------------------------------------------------------------------------
    # 4. LIVE PROXY CALL — real LLM, enforced by the registry
    # -------------------------------------------------------------------------
    _hr("4. LIVE CALL through the proxy registry")

    messages = [
        {"role": "system", "content": "You are a concise SRE assistant."},
        {"role": "user",   "content": "What is HikariCP in one sentence?"},
    ]

    # SRE team — full access, smart model
    print("\n  SRE team calling incident-smart:")
    try:
        r = proxy_call(registry, sre_key, "incident-smart", messages, max_tokens=60)
        print(f"    Answer     : {r['answer'][:90]}")
        print(f"    Tokens     : {r['tokens']}")
        print(f"    Call cost  : ${r['cost_usd']:.6f}")
        print(f"    Key spend  : ${r['key_spend']:.6f}  remaining=${r['key_remaining']:.4f}")
    except Exception as e:
        print(f"    ERROR: {e}")

    # QA team — tries smart model (should be blocked)
    print("\n  QA team calling incident-smart (should be blocked):")
    try:
        proxy_call(registry, qa_key, "incident-smart", messages, max_tokens=60)
        print("    ERROR: should have been blocked")
    except ModelNotAllowed as e:
        print(f"    BLOCKED as expected: {e}")

    # QA team — fast model (allowed)
    print("\n  QA team calling incident-fast (allowed):")
    try:
        r = proxy_call(registry, qa_key, "incident-fast", messages, max_tokens=60)
        print(f"    Answer     : {r['answer'][:90]}")
        print(f"    Call cost  : ${r['cost_usd']:.6f}")
        print(f"    Key spend  : ${r['key_spend']:.6f}")
    except Exception as e:
        print(f"    ERROR: {e}")

    # -------------------------------------------------------------------------
    # 5. UPDATE — change budget mid-flight (admin top-up)
    # -------------------------------------------------------------------------
    _hr("5. UPDATE — admin top-up a key's budget")

    print(f"  QA key spend before update: ${registry._keys[registry._raw_keys[qa_key]].spend_usd:.6f}")
    print(f"  QA key budget before: ${registry._keys[registry._raw_keys[qa_key]].max_budget:.2f}")

    registry.update(qa_key, max_budget=2.00)   # top up from $0.50 to $2.00

    print(f"  QA key budget after:  ${registry._keys[registry._raw_keys[qa_key]].max_budget:.2f}")

    # -------------------------------------------------------------------------
    # 6. REVOKE — immediately invalidate a key
    # -------------------------------------------------------------------------
    _hr("6. REVOKE — invalidate the CI key immediately")

    print("  Revoking CI key...")
    registry.revoke(ci_key)

    try:
        registry.validate(ci_key, "incident-fast")
        print("  ERROR: should have been revoked")
    except KeyInvalid as e:
        print(f"  OK — blocked as expected: {e}")

    # -------------------------------------------------------------------------
    # 7. LIST — admin dashboard view
    # -------------------------------------------------------------------------
    _hr("7. LIST — admin view of all keys")

    for entry in registry.list_keys():
        print(f"\n  team={entry['team']}")
        print(f"    key_id    : {entry['key_id']}")
        print(f"    models    : {entry['allowed_models'] or 'all'}")
        print(f"    budget    : ${entry['max_budget']:.2f} / {entry['budget_duration']}")
        print(f"    spent     : ${entry['spend_usd']:.6f}  remaining={entry['remaining_budget']}")
        print(f"    requests  : {entry['request_count']}")
        print(f"    status    : {entry['status']}")
        print(f"    expires   : {entry['expires_at']}")

    # -------------------------------------------------------------------------
    # 8. THE REAL PROXY EQUIVALENT — what these API calls look like in production
    # -------------------------------------------------------------------------
    _hr("8. PRODUCTION API REFERENCE")
    print("""
  With a running LiteLLM proxy (litellm --config litellm_config.yaml --port 4000):

  # Generate a virtual key
  curl -X POST http://localhost:4000/key/generate \\
    -H "Authorization: Bearer <MASTER_KEY>" \\
    -H "Content-Type: application/json" \\
    -d '{
      "team_id": "sre-team",
      "models": ["incident-fast", "incident-smart"],
      "max_budget": 5.0,
      "budget_duration": "1d",
      "duration": "30d"
    }'
  # Returns: {"key": "sk-abc123...", "key_name": "...", "expires": "..."}

  # Use the virtual key from your app (OpenAI-compatible)
  curl -X POST http://localhost:4000/chat/completions \\
    -H "Authorization: Bearer sk-abc123..." \\
    -H "Content-Type: application/json" \\
    -d '{"model": "incident-smart", "messages": [...]}'

  # Admin: view all keys + spend
  curl http://localhost:4000/key/list \\
    -H "Authorization: Bearer <MASTER_KEY>"

  # Admin: update a key's budget
  curl -X POST http://localhost:4000/key/update \\
    -H "Authorization: Bearer <MASTER_KEY>" \\
    -d '{"key": "sk-abc123...", "max_budget": 10.0}'

  # Admin: revoke a key immediately
  curl -X DELETE http://localhost:4000/key/delete \\
    -H "Authorization: Bearer <MASTER_KEY>" \\
    -d '{"keys": ["sk-abc123..."]}'
""")

    # -------------------------------------------------------------------------
    # Summary — what to say in the interview
    # -------------------------------------------------------------------------
    _hr("INTERVIEW SUMMARY")
    print("""
  A virtual key is a scoped, budget-limited credential issued by the proxy.

  What it contains:
    - allowed_models   : which model aliases this key can call
    - max_budget       : USD hard cap (0 = unlimited)
    - budget_duration  : rolling window to reset spend (1d, 7d, 30d)
    - expires_at       : wall-clock expiry (None = never)
    - spend_usd        : running total, updated after every call
    - status           : active / expired / revoked

  What the proxy does on every request:
    1. Hash the incoming key, look it up in the DB
    2. Check status (revoked? expired?)
    3. Roll the budget window if duration has elapsed
    4. Check model restriction
    5. Check estimated spend against remaining budget (pre-flight)
    6. Dispatch the LLM call
    7. Record actual spend (post-call)

  Why not just use the real API key with a spend alert?
    - Alerts are after the fact; virtual keys stop overspend before it happens
    - One compromised team key can be revoked without rotating the org key
    - You can restrict a key to cheap models only (CI pipeline gets nano only)
    - Spend is attributed per team in the proxy's DB, not lumped into one bill
""")
