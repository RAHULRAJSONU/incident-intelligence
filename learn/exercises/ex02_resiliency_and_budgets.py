"""
EXERCISE 02: Production Resiliency & Token Budgets
==================================================
PRIMM — Predict BEFORE running:
  1. In INC-1001, 5 fixed retries with 0 jitter multiplied traffic by 4.6x.
     Why does adding random jitter prevent synchronized thundering-herd spikes?
  2. When a CircuitBreaker is OPEN, should it execute the wrapped call or fail fast?
  3. If a conversation has 5 messages and budget=100 tokens, should trim_history
     keep the oldest messages or the newest messages?

Run productive-failure demo:
  uv run python learn/exercises/ex02_resiliency_and_budgets.py

Verify your TODO implementations:
  uv run python learn/exercises/ex02_resiliency_and_budgets.py --check
"""
from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path
from typing import Callable, TypeVar

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learn._common import print_primm_header

T = TypeVar("T")


# ---------------------------------------------------------------------------
# PRODUCTIVE FAILURE OPENER: Unjittered Retry Storm
# ---------------------------------------------------------------------------

def demo_productive_failure() -> None:
    print_primm_header(
        "EX02 — Resiliency & Token Budgets (Productive Failure)",
        subgoals=[
            "Subgoal 1: Compute capped exponential backoff with positive jitter",
            "Subgoal 2: Guard failing dependencies with a CLOSED/OPEN/HALF_OPEN circuit breaker",
            "Subgoal 3: Trim conversation history newest-first inside a token budget",
        ],
        predict_questions=[
            "What happens to latency and DB load when 1,000 callers retry at exact t+100ms?",
            "After failure_threshold failures, what should the next call do immediately?",
        ],
    )
    print("Simulated INC-1001 storm: 100 callers hit DB timeout, retry 5x at fixed 50ms.")
    print("  All 100 callers wake up at the exact same millisecond -> 500 synchronized hits!\n")


# ---------------------------------------------------------------------------
# FADED EXERCISE 1 — Subgoal 1: Exponential Backoff + Jitter
# ---------------------------------------------------------------------------

def compute_backoff(
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter_fraction: float = 0.25,
    rand_val: float = 0.5,
) -> float:
    """
    Compute retry delay:
      raw = min(max_delay, base_delay * (2 ** attempt))
      return raw + raw * jitter_fraction * rand_val
    (rand_val in [0.0, 1.0] is passed explicitly for deterministic testing.)
    """
    # TODO (Subgoal 1): implement capped exponential backoff + proportional jitter
    raise NotImplementedError("TODO: implement compute_backoff")


# ---------------------------------------------------------------------------
# FADED EXERCISE 2 — Subgoal 2: Circuit Breaker State Machine
# ---------------------------------------------------------------------------

class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitOpenError(RuntimeError):
    pass


class SimpleCircuitBreaker:
    """Minimal 3-state circuit breaker with deterministic clock injection."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock or (lambda: 0.0)
        self.state = CircuitState.CLOSED
        self.failures = 0
        self.opened_at: float | None = None

    def call(self, fn: Callable[[], T]) -> T:
        """
        Subgoal 2 rules:
          1. If OPEN: if elapsed >= recovery_timeout, transition to HALF_OPEN;
             otherwise raise CircuitOpenError WITHOUT calling fn().
          2. Execute fn():
             - On success: reset failures=0 and set state=CLOSED; return result.
             - On exception: increment failures; if failures >= failure_threshold
               (or was HALF_OPEN), set state=OPEN and opened_at=self._clock(); re-raise.
        """
        # TODO (Subgoal 2): implement circuit breaker state transitions
        raise NotImplementedError("TODO: implement SimpleCircuitBreaker.call")


# ---------------------------------------------------------------------------
# FADED EXERCISE 3 — Subgoal 3: Sliding-Window History Trimming
# ---------------------------------------------------------------------------

def trim_messages_to_budget(
    messages: list[dict[str, str]],
    max_tokens: int,
    token_counter: Callable[[str], int] | None = None,
) -> list[dict[str, str]]:
    """
    Keep as many *most recent* messages as fit inside max_tokens (chronological order).
    Each message costs token_counter(msg['content']) + 4 overhead tokens.
    """
    count_fn = token_counter or (lambda s: max(1, len(s) // 4))
    # TODO (Subgoal 3): walk newest-first, stop before exceeding max_tokens, return chronological
    raise NotImplementedError("TODO: implement trim_messages_to_budget")


# ---------------------------------------------------------------------------
# VERIFICATION HARNESS
# ---------------------------------------------------------------------------

def check() -> None:
    # 1. Backoff + jitter
    d0 = compute_backoff(0, base_delay=1.0, max_delay=10.0, jitter_fraction=0.2, rand_val=0.0)
    d1 = compute_backoff(1, base_delay=1.0, max_delay=10.0, jitter_fraction=0.2, rand_val=0.5)
    d5 = compute_backoff(5, base_delay=1.0, max_delay=10.0, jitter_fraction=0.0, rand_val=1.0)
    assert d0 == 1.0
    assert abs(d1 - 2.2) < 1e-9
    assert d5 == 10.0

    # 2. Circuit breaker
    now = [0.0]
    cb = SimpleCircuitBreaker(failure_threshold=2, recovery_timeout=10.0, clock=lambda: now[0])

    def fail():
        raise ConnectionError("down")

    for _ in range(2):
        try:
            cb.call(fail)
        except ConnectionError:
            pass
    assert cb.state == CircuitState.OPEN

    called = [False]
    try:
        cb.call(lambda: called.__setitem__(0, True))
        assert False, "Expected CircuitOpenError while OPEN"
    except CircuitOpenError:
        assert called[0] is False

    now[0] = 15.0  # past recovery_timeout -> HALF_OPEN probe -> CLOSED on success
    assert cb.call(lambda: "ok") == "ok"
    assert cb.state == CircuitState.CLOSED

    # 3. History trimming
    msgs = [
        {"role": "user", "content": "a" * 80},      # 20 + 4 = 24
        {"role": "assistant", "content": "b" * 80}, # 24
        {"role": "user", "content": "c" * 40},      # 10 + 4 = 14
    ]
    kept = trim_messages_to_budget(msgs, max_tokens=40)
    assert [m["content"][0] for m in kept] == ["b", "c"], f"Got {kept}"
    print("[PASS] EX02 all assertions passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        demo_productive_failure()
        print("Next: implement TODOs in this file, then run with --check")
