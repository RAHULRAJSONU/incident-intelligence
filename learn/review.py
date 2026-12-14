"""
Spaced-Repetition & Retrieval-Practice CLI (`learn/review.py`)
==============================================================
Implements Dunlosky et al. (2013) High-Utility techniques:
  - Retrieval Practice (active recall prompts + self-explanation)
  - Distributed Practice (1d -> 3d -> 7d -> 21d spacing intervals)

Commands:
  uv run python learn/review.py status
  uv run python learn/review.py due
  uv run python learn/review.py mark <topic_id> --pass
  uv run python learn/review.py mark <topic_id> --fail
  uv run python learn/review.py quiz
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

INTERVAL_DAYS = (1, 3, 7, 21)
DEFAULT_STATE_FILE = Path(__file__).resolve().parent.parent / ".learn_progress.json"


@dataclass(frozen=True)
class ReviewCard:
    id: str
    stage: str
    title: str
    recall_prompt: str
    expected_key_points: str
    practice_ref: str


CARDS: tuple[ReviewCard, ...] = (
    ReviewCard(
        id="prompts-grounding",
        stage="Stage 1: Foundations",
        title="Strict Grounding & Negative Constraints",
        recall_prompt="Why is temperature=0 insufficient alone to stop hallucinations in RAG, and what prompt invariant must pair with it?",
        expected_key_points="Pair temperature=0 with an explicit negative constraint ('Not found in provided context') and an abstention gate before generation.",
        practice_ref="learn/02_prompts.py",
    ),
    ReviewCard(
        id="hybrid-rrf",
        stage="Stage 2: Retrieval & Evals",
        title="Hybrid Search + Reciprocal Rank Fusion",
        recall_prompt="Write the RRF scoring formula from memory and explain why RRF avoids calibrating BM25 vs cosine scores.",
        expected_key_points="score(d) = sum(1 / (k + rank_i(d))), typically k=60; uses rank positions only, making incompatible score scales comparable.",
        practice_ref="learn/exercises/ex01_hybrid_search_rrf_mmr.py",
    ),
    ReviewCard(
        id="mmr-diversity",
        stage="Stage 2: Retrieval & Evals",
        title="MMR Diversity Selection",
        recall_prompt="In MMR, what happens as lambda moves from 1.0 toward 0.0, and what bug occurs if you index mmr_scores by doc index?",
        expected_key_points="lambda=1.0 is pure relevance; lower lambda penalizes similarity to already-selected docs. mmr_scores is sized to `remaining`, not `docs`.",
        practice_ref="learn/exercises/ex01_hybrid_search_rrf_mmr.py",
    ),
    ReviewCard(
        id="rag-evals",
        stage="Stage 2: Retrieval & Evals",
        title="Retrieval vs Generation Metrics",
        recall_prompt="Distinguish Context Recall, Context Precision, Faithfulness, and MRR.",
        expected_key_points="Recall=needed facts retrieved; Precision=retrieved chunks relevant; Faithfulness=answer supported by context; MRR=1/rank of first hit.",
        practice_ref="learn/exercises/ex04_rag_evals_and_transfer.py",
    ),
    ReviewCard(
        id="intent-kg",
        stage="Stage 3: Stateful & Multi-Agent",
        title="Intent Routing & Multi-Hop KG",
        recall_prompt="Which query class routes to KG traversal vs vector search vs hybrid, and why do 2-hop queries need a KG?",
        expected_key_points="Structured entities/relations -> KG; exploratory NL -> vector; mixed -> hybrid. Multi-hop links (INC->causedBy->Component<-covers<-RB) vanish in flat chunks.",
        practice_ref="learn/exercises/ex03_intent_and_kg_routing.py",
    ),
    ReviewCard(
        id="react-vs-rewoo",
        stage="Stage 3: Stateful & Multi-Agent",
        title="ReACT vs ReWOO / Parallel Fan-Out",
        recall_prompt="When does ReWOO or LangGraph Send fan-out beat ReACT, and when is ReACT still required?",
        expected_key_points="Parallel fan-out wins for independent tool calls (latency = max instead of sum); ReACT is needed when step N depends on step N-1's observation.",
        practice_ref="learn/14_react_rewoo.py",
    ),
    ReviewCard(
        id="resiliency-jitter",
        stage="Stage 4: Production Harness",
        title="Exponential Backoff, Jitter & Circuit Breaker",
        recall_prompt="Explain how fixed retries caused 4.6x load in INC-1001 and describe the 3 circuit-breaker state transitions.",
        expected_key_points="Synchronized retries create thundering herds; jitter spreads wakeups. CLOSED -> OPEN (threshold) -> HALF_OPEN (after timeout) -> CLOSED/OPEN.",
        practice_ref="learn/exercises/ex02_resiliency_and_budgets.py",
    ),
    ReviewCard(
        id="token-budget-security",
        stage="Stage 4: Production Harness",
        title="Token Budgets & Tool Security",
        recall_prompt="Why walk newest-first in history trimming, and why is eval() banned in agent tools?",
        expected_key_points="Newest-first preserves active turn context inside max_tokens; eval() allows arbitrary code execution via prompt injection—use AST/schema validation.",
        practice_ref="learn/harness-engineering/examples/05-full-template/agent.py",
    ),
    ReviewCard(
        id="structured-citations",
        stage="Stage 1: Foundations",
        title="Structured Output & Verified Citations",
        recall_prompt="Why validate [n] citations against the retrieved chunk slice instead of trusting raw LLM citation numbers?",
        expected_key_points="LLMs can hallucinate out-of-range markers ([99]); checking 1 <= n <= len(chunks) guarantees every rendered citation points to retrieved evidence.",
        practice_ref="learn/exercises/ex05_prompts_and_structured_output.py",
    ),
    ReviewCard(
        id="langgraph-fanout-guard",
        stage="Stage 3: Stateful & Multi-Agent",
        title="Parallel Send Fan-Out & Loop Bounds",
        recall_prompt="Why pair operator.add list reducers with max_steps guards in cyclic or fan-out LangGraph flows?",
        expected_key_points="operator.add merges concurrent Send branch updates instead of overwriting; max_steps guarantees termination if tool errors keep re-triggering calls.",
        practice_ref="learn/exercises/ex06_langgraph_and_tools.py",
    ),
    ReviewCard(
        id="zero-trust-tenant-memory",
        stage="Stage 4: Production Harness",
        title="Canonical HMAC & Tenant Memory Isolation",
        recall_prompt="Why require canonical sorted JSON before HMAC-SHA256 signing and tenant_id key prefixes in Redis episodic stores?",
        expected_key_points="Unsorted dict keys change HMAC digests across services; tenant_id key prefixes prevent cross-tenant incident recall leakage.",
        practice_ref="learn/exercises/ex07_memory_and_zero_trust.py",
    ),
    ReviewCard(
        id="cost-tier-virtual-keys",
        stage="Stage 4: Production Harness",
        title="Tier Routing, Virtual Keys & Tail Latency",
        recall_prompt="Why track p95 latency alongside mean latency, and why check virtual-key USD budgets atomically before LLM dispatch?",
        expected_key_points="Mean hides tail SLA breaches (slow 5%); atomic sliding-window RPM + USD checks stop runaway spend before calling upstream providers.",
        practice_ref="learn/exercises/ex08_production_routing_observability.py",
    ),
)


def load_progress(state_file: Path = DEFAULT_STATE_FILE) -> dict[str, Any]:
    if not state_file.exists():
        return {"cards": {}}
    with state_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_progress(data: dict[str, Any], state_file: Path = DEFAULT_STATE_FILE) -> None:
    with state_file.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def record_review(
    card_id: str,
    passed: bool,
    now: datetime | None = None,
    state_file: Path = DEFAULT_STATE_FILE,
) -> dict[str, Any]:
    valid_ids = {c.id for c in CARDS}
    if card_id not in valid_ids:
        raise ValueError(f"Unknown topic id '{card_id}'. Valid: {sorted(valid_ids)}")

    now_dt = now or datetime.now(timezone.utc)
    data = load_progress(state_file)
    entry = data["cards"].get(card_id, {"reps": 0, "interval_days": 0})

    if passed:
        reps = entry.get("reps", 0) + 1
        interval = INTERVAL_DAYS[min(reps - 1, len(INTERVAL_DAYS) - 1)]
    else:
        reps = 0
        interval = INTERVAL_DAYS[0]

    due_at = (now_dt + timedelta(days=interval)).isoformat()
    data["cards"][card_id] = {
        "reps": reps,
        "interval_days": interval,
        "last_reviewed": now_dt.isoformat(),
        "due_at": due_at,
    }
    save_progress(data, state_file)
    return data["cards"][card_id]


def get_due_cards(
    now: datetime | None = None,
    state_file: Path = DEFAULT_STATE_FILE,
) -> list[ReviewCard]:
    now_dt = now or datetime.now(timezone.utc)
    data = load_progress(state_file)
    due: list[ReviewCard] = []
    for card in CARDS:
        entry = data["cards"].get(card.id)
        if not entry:
            due.append(card)
            continue
        due_dt = datetime.fromisoformat(entry["due_at"])
        if due_dt <= now_dt:
            due.append(card)
    return due


def cmd_status(state_file: Path = DEFAULT_STATE_FILE) -> None:
    data = load_progress(state_file)
    due_ids = {c.id for c in get_due_cards(state_file=state_file)}
    print(f"Spaced Review Status ({len(due_ids)}/{len(CARDS)} due now):\n")
    for card in CARDS:
        entry = data["cards"].get(card.id)
        state = "DUE NOW" if card.id in due_ids else f"next in {entry['interval_days']}d"
        reps = entry["reps"] if entry else 0
        print(f"  [{state:<11}] {card.id:<22} (reps={reps}) — {card.title}")


def cmd_due(state_file: Path = DEFAULT_STATE_FILE) -> None:
    due = get_due_cards(state_file=state_file)
    if not due:
        print("All topics reviewed! Nothing due right now.")
        return
    print(f"{len(due)} topic(s) due for retrieval practice:\n")
    for card in due:
        print(f"- {card.id} ({card.stage}): {card.title}")
        print(f"  Recall : {card.recall_prompt}")
        print(f"  Verify : {card.practice_ref}\n")


def cmd_quiz(state_file: Path = DEFAULT_STATE_FILE) -> None:
    due = get_due_cards(state_file=state_file)
    if not due:
        print("All topics up to date! Run `status` to view next intervals.")
        return
    for card in due:
        print("=" * 70)
        print(f"[{card.stage}] {card.title} ({card.id})")
        print("=" * 70)
        print(f"Recall prompt: {card.recall_prompt}\n")
        ans = input("Type your explanation (or 'q' to stop): ").strip()
        if ans.lower() == "q":
            break
        print(f"\nKey points to check:\n  {card.expected_key_points}")
        print(f"Hands-on ref: {card.practice_ref}")
        grade = input("Did you recall the core mechanism accurately? [y/n]: ").strip().lower()
        updated = record_review(card.id, passed=(grade == "y"), state_file=state_file)
        print(f"Scheduled next review in {updated['interval_days']} day(s).\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Spaced-repetition review CLI for learn/")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Show spaced-repetition schedule")
    sub.add_parser("due", help="List topics due for retrieval practice")
    sub.add_parser("quiz", help="Interactive retrieval-practice session")
    mark_p = sub.add_parser("mark", help="Record pass/fail for a topic")
    mark_p.add_argument("topic_id")
    grp = mark_p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pass", dest="passed", action="store_true")
    grp.add_argument("--fail", dest="passed", action="store_false")

    args = parser.parse_args()
    if args.cmd == "status":
        cmd_status()
    elif args.cmd == "due":
        cmd_due()
    elif args.cmd == "quiz":
        cmd_quiz()
    elif args.cmd == "mark":
        res = record_review(args.topic_id, passed=args.passed)
        print(f"Recorded {args.topic_id}: reps={res['reps']}, next in {res['interval_days']}d")


if __name__ == "__main__":
    main()
