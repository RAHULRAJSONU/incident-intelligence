"""
CONCEPT: Resiliency for AI Agents
====================================
LLM APIs fail in ways that differ from normal HTTP services:
  - Rate limits (429)      — you sent too many tokens/requests per minute
  - Overload (503/529)     — provider is saturated
  - Timeout                — model took too long
  - Context overflow       — prompt exceeded the model's context window
  - Invalid tool call      — model hallucinated a non-existent tool name

This file teaches four resiliency patterns:
  1. Retry with exponential backoff + jitter     (tenacity)
  2. Circuit breaker — stop hammering a dead provider
  3. Fallback across providers                   (LiteLLM)
  4. Timeout guard on the whole agent turn

Run: uv run python learn/20_resiliency.py
Requires: GROQ_API_KEY in .env
"""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import litellm
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
    before_sleep_log,
)
import logging

try:
    from learn._common import is_mock_mode, litellm_completion, print_primm_header
except ModuleNotFoundError:
    from _common import is_mock_mode, litellm_completion, print_primm_header

if is_mock_mode():
    API_KEY = "mock-key"
    MODEL = "groq/llama-3.3-70b-versatile"
    FALLBACK_DEFAULT_MODEL = MODEL
else:
    from incident_intelligence.config import get_settings

    settings = get_settings()
    API_KEY = settings.groq_api_key.get_secret_value()
    FALLBACK_DEFAULT_MODEL = f"groq/{settings.groq_model}"
    MODEL = FALLBACK_DEFAULT_MODEL

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. RETRY WITH EXPONENTIAL BACKOFF + JITTER
#
# Why jitter? Without it, all retry attempts arrive at the same time (a
# "thundering herd"). Adding random jitter spreads them out.
#
# Pattern: wait 1s, 2s, 4s, 8s … up to 60s, with ±50% random jitter.
# Stop after 4 attempts total (1 original + 3 retries).
# ---------------------------------------------------------------------------

class RateLimitError(Exception):
    pass

class ServiceUnavailableError(Exception):
    pass


def _is_retryable(exc: BaseException) -> bool:
    """True for transient errors we should retry; False for permanent errors."""
    msg = str(exc).lower()
    return any(keyword in msg for keyword in ["429", "503", "529", "rate limit", "overloaded", "timeout"])


@retry(
    retry=retry_if_exception_type((RateLimitError, ServiceUnavailableError, litellm.exceptions.RateLimitError)),
    wait=wait_exponential_jitter(initial=1, max=60, jitter=2),
    stop=stop_after_attempt(4),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)
def call_llm_with_retry(messages: list[dict], max_tokens: int = 150) -> str:
    """
    LLM call wrapped with retry logic.
    tenacity handles the wait and attempt counting automatically.
    """
    response = litellm_completion(
        model=MODEL,
        messages=messages,
        api_key=API_KEY,
        max_tokens=max_tokens,
        temperature=0,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# 2. CIRCUIT BREAKER
#
# A circuit breaker tracks recent failures. When failures exceed a threshold
# the circuit "opens" and all calls are rejected immediately (fail fast).
# After a cooldown the circuit moves to "half-open" to test recovery.
#
# States:
#   CLOSED     → normal operation, failures tracked
#   OPEN       → all calls rejected immediately
#   HALF_OPEN  → one probe call allowed; success → CLOSED, failure → OPEN
# ---------------------------------------------------------------------------

class CircuitState(Enum):
    CLOSED    = "CLOSED"
    OPEN      = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass
class CircuitBreaker:
    name: str
    failure_threshold: int   = 3      # open after this many failures in the window
    recovery_timeout: float  = 30.0   # seconds before trying half-open
    window_size: int         = 10     # track last N calls

    _state: CircuitState    = field(default=CircuitState.CLOSED, init=False)
    _failures: deque        = field(default_factory=lambda: deque(maxlen=10), init=False)
    _opened_at: float       = field(default=0.0, init=False)

    def call(self, fn: Callable[[], Any]) -> Any:
        if self._state == CircuitState.OPEN:
            if time.monotonic() - self._opened_at < self.recovery_timeout:
                raise RuntimeError(
                    f"Circuit '{self.name}' is OPEN — provider assumed down. "
                    f"Retry in {self.recovery_timeout - (time.monotonic() - self._opened_at):.0f}s"
                )
            # Cooldown elapsed → try one probe
            self._state = CircuitState.HALF_OPEN
            print(f"  [{self.name}] Circuit HALF_OPEN — probing...")

        try:
            result = fn()
            self._on_success()
            return result
        except Exception as exc:
            self._on_failure(exc)
            raise

    def _on_success(self) -> None:
        self._failures.append(False)
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.CLOSED
            print(f"  [{self.name}] Circuit CLOSED — provider recovered")

    def _on_failure(self, exc: Exception) -> None:
        self._failures.append(True)
        recent_failures = sum(self._failures)
        if recent_failures >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()
            print(f"  [{self.name}] Circuit OPEN after {recent_failures} failures — {exc}")

    @property
    def state(self) -> CircuitState:
        return self._state


# ---------------------------------------------------------------------------
# 3. FALLBACK ACROSS PROVIDERS
#
# LiteLLM's fallbacks parameter tries alternative models automatically.
# If the primary model fails (rate limit, timeout, error), it moves to the
# next model in the list without any extra code.
# ---------------------------------------------------------------------------

FALLBACK_MODELS = [
    FALLBACK_DEFAULT_MODEL,          # primary
    "groq/allam-2-7b",               # first fallback (cheaper, faster)
    # "openai/gpt-4o-mini",          # second fallback (different provider)
    # "bedrock/nova-micro",          # third fallback (AWS)
]


def call_with_fallback(messages: list[dict], max_tokens: int = 150) -> dict[str, Any]:
    """Try each model in order; return the first successful response."""
    for i, model in enumerate(FALLBACK_MODELS):
        try:
            t0 = time.perf_counter()
            response = litellm_completion(
                model=model,
                messages=messages,
                api_key=API_KEY,
                max_tokens=max_tokens,
                temperature=0,
                timeout=10,     # per-model timeout in seconds
            )
            return {
                "answer": response.choices[0].message.content,
                "model":  model,
                "attempt": i + 1,
                "latency_ms": round((time.perf_counter() - t0) * 1000),
            }
        except Exception as exc:
            print(f"  Model {model} failed (attempt {i+1}): {str(exc)[:60]}")
            if i == len(FALLBACK_MODELS) - 1:
                raise RuntimeError("All fallback models exhausted") from exc
    raise RuntimeError("Unreachable")


# ---------------------------------------------------------------------------
# 4. TIMEOUT GUARD — wrap the entire agent turn
#
# An agent in a ReACT loop could call tools indefinitely. Set a wall-clock
# budget for the whole turn so a single bad question can't stall the system.
# ---------------------------------------------------------------------------

import threading


class TurnTimeout(RuntimeError):
    pass


def with_timeout(fn: Callable[[], Any], seconds: float) -> Any:
    """
    Run fn() on a thread; raise TurnTimeout if it takes longer than `seconds`.
    Use this around agent.invoke() calls in production.
    """
    result: list[Any] = []
    error:  list[BaseException] = []

    def target():
        try:
            result.append(fn())
        except Exception as exc:
            error.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=seconds)

    if thread.is_alive():
        raise TurnTimeout(f"Agent turn exceeded {seconds}s budget")
    if error:
        raise error[0]
    return result[0]


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print_primm_header(
        title="20 — Resiliency (Retry+Jitter, Circuit Breaker, Fallback, Timeout)",
        subgoals=[
            "Retry transient 429/503 faults with exponential backoff + jitter",
            "Fail fast via CircuitBreaker CLOSED -> OPEN -> HALF_OPEN state machine",
            "Combine multi-model fallbacks with a hard wall-clock turn timeout",
        ],
        predict_questions=[
            "After failure_threshold failures, why does Call 3 fail fast without running fn()?",
            "Why must retries be combined with jitter AND a deadline timeout?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic resiliency walkthrough]\n")
    MESSAGES = [
        {"role": "system", "content": "You are a concise SRE assistant."},
        {"role": "user",   "content": "What is HikariCP in one sentence?"},
    ]

    # --- Retry ---
    print("=== 1. Retry with Exponential Backoff + Jitter ===")
    try:
        answer = call_llm_with_retry(MESSAGES)
        safe = answer.strip().encode("ascii", "replace").decode("ascii")
        print(f"  Answer: {safe[:100]}")
    except Exception as e:
        print(f"  Failed after all retries: {e}")

    # --- Circuit breaker ---
    print("\n=== 2. Circuit Breaker ===")
    breaker = CircuitBreaker(name="groq-primary", failure_threshold=2, recovery_timeout=5)

    # Simulate two failures to open the circuit
    fail_count = 0
    for i in range(4):
        try:
            def call():
                global fail_count
                if fail_count < 2:
                    fail_count += 1
                    raise ConnectionError("Simulated provider failure")
                return "recovered"
            result = breaker.call(call)
            print(f"  Call {i+1}: OK — {result} (state={breaker.state.value})")
        except RuntimeError as e:
            print(f"  Call {i+1}: REJECTED — {str(e)[:70]} (state={breaker.state.value})")
        except Exception as e:
            print(f"  Call {i+1}: ERROR — {str(e)[:70]} (state={breaker.state.value})")

    # --- Fallback ---
    print("\n=== 3. Provider Fallback ===")
    try:
        result = call_with_fallback(MESSAGES)
        safe = result['answer'].strip().encode("ascii", "replace").decode("ascii")
        print(f"  Answered by: {result['model']} (attempt {result['attempt']}, {result['latency_ms']}ms)")
        print(f"  Answer: {safe[:100]}")
    except Exception as e:
        print(f"  All fallbacks failed: {e}")

    # --- Timeout guard ---
    print("\n=== 4. Turn Timeout ===")
    # Fast call — should succeed
    try:
        answer = with_timeout(
            lambda: call_llm_with_retry(MESSAGES, max_tokens=20),
            seconds=15,
        )
        safe = answer.strip().encode("ascii", "replace").decode("ascii")
        print(f"  Within budget: {safe[:80]}")
    except TurnTimeout:
        print("  Timed out — agent exceeded turn budget")
    except Exception as e:
        print(f"  Error: {e}")

    # Simulated timeout
    try:
        def slow_fn():
            time.sleep(0.4)
            return "too slow"
        with_timeout(slow_fn, seconds=0.05)
    except TurnTimeout as e:
        print(f"  Simulated timeout caught: {e}")

    print()
    print("Key takeaways:")
    print("  - Retry: handles transient errors (429, 503). Jitter prevents thundering herd.")
    print("  - Circuit breaker: stops retry loops from amplifying a dead provider.")
    print("  - Fallback: multi-provider redundancy with zero code change per provider.")
    print("  - Timeout: prevents a runaway agent loop from blocking indefinitely.")
