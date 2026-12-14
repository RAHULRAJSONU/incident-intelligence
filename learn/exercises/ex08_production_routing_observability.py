"""
EXERCISE 08: Cost-Aware Tier Routing, Virtual-Key Budgets & Trace Spans
=======================================================================
PRIMM — Predict BEFORE running:
  1. Why does routing `"ping"` or simple status lookups to a frontier 70B model hurt both p99 latency and budget?
  2. Why must virtual-key rate limits and USD budgets check atomically BEFORE invoking an upstream LLM?
  3. Which percentile (mean vs p95) best detects tail latency regressions in production RAG?

Run productive-failure demo:
  uv run python learn/exercises/ex08_production_routing_observability.py

Verify your TODO implementations:
  uv run python learn/exercises/ex08_production_routing_observability.py --check
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learn._common import print_primm_header


def demo_productive_failure() -> None:
    print_primm_header(
        "EX08 — Conditional Tier Routing, Virtual Keys & Observability",
        subgoals=[
            "Subgoal 1: Classify query complexity into nano / mid / frontier model tiers",
            "Subgoal 2: Enforce sliding-window RPM + USD virtual-key budgets",
            "Subgoal 3: Summarize p95 latency, error rate & token spend from spans",
        ],
        predict_questions=[
            "Which query cues warrant escalating straight to `frontier` instead of `nano`?",
            "Why can mean latency hide severe timeout problems suffered by 5% of queries?",
        ],
    )
    print("Failure: unrouted traffic sends trivial FAQs to frontier models -> 5x cost spike.")
    print("Implement TODOs 1..3 below, then run with `--check`.")


# ---------------------------------------------------------------------------
# TODO 1: Conditional model tier selector
# ---------------------------------------------------------------------------
def select_model_tier(query: str) -> str:
    """
    Return:
      - `"frontier"` if any of `("why", "root cause", "design", "sev-1", "runbook")` in `query.lower()`
      - `"mid"` if any of `("compare", "summarize", "summarise", "difference")` in `query.lower()` or len(query) > 100
      - `"nano"` otherwise
    """
    raise NotImplementedError("TODO 1: implement query complexity -> model tier router")


# ---------------------------------------------------------------------------
# TODO 2: Sliding-window rate limit + virtual-key USD budget
# ---------------------------------------------------------------------------
@dataclass
class VirtualKeyTracker:
    rpm_limit: int = 3
    budget_usd: float = 0.05
    spent_usd: float = 0.0
    timestamps: list[float] = field(default_factory=list)

    def try_consume(self, now: float, est_cost_usd: float) -> tuple[bool, str]:
        """
        Prune timestamps strictly older than `now - 60.0`.
        If `len(self.timestamps) >= self.rpm_limit`, return `(False, "rate_limited")`.
        If `self.spent_usd + est_cost_usd > self.budget_usd`, return `(False, "budget_exceeded")`.
        Otherwise append `now`, add `est_cost_usd` to `self.spent_usd`, and return `(True, "allowed")`.
        """
        raise NotImplementedError("TODO 2: implement atomic RPM + budget gate")


# ---------------------------------------------------------------------------
# TODO 3: Compute observability metrics from trace spans
# ---------------------------------------------------------------------------
def summarize_spans(latencies_ms: Sequence[float], errors: int) -> dict[str, float]:
    """
    Given non-empty `latencies_ms` and total `errors`, compute:
      - `count`: len(latencies_ms)
      - `p95_ms`: value at sorted index `max(0, math.ceil(0.95 * len) - 1)`
      - `error_rate`: `errors / len(latencies_ms)`
    """
    raise NotImplementedError("TODO 3: compute count, p95_ms, and error_rate")


def run_checks(
    tier_fn: Callable[[str], str] = select_model_tier,
    tracker_cls: type[VirtualKeyTracker] = VirtualKeyTracker,
    summary_fn: Callable[[Sequence[float], int], dict[str, float]] = summarize_spans,
) -> None:
    assert tier_fn("What is the health endpoint?") == "nano"
    assert tier_fn("Summarize INC-1001 vs INC-1002") == "mid"
    assert tier_fn("Why did SEV-1 customer-api fail?") == "frontier"

    vk = tracker_cls(rpm_limit=2, budget_usd=0.05)
    assert vk.try_consume(10.0, 0.02) == (True, "allowed")
    assert vk.try_consume(20.0, 0.02) == (True, "allowed")
    assert vk.try_consume(30.0, 0.01) == (False, "rate_limited")
    assert vk.try_consume(80.0, 0.02) == (False, "budget_exceeded")
    assert vk.try_consume(85.0, 0.01) == (True, "allowed")

    stats = summary_fn([10.0, 20.0, 30.0, 40.0, 500.0], errors=1)
    assert stats["count"] == 5
    assert stats["p95_ms"] == 500.0
    assert abs(stats["error_rate"] - 0.2) < 1e-9
    print("[PASS] EX08 checks passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_checks()
    else:
        demo_productive_failure()
