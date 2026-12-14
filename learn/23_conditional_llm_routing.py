"""
CONCEPT: Conditional LLM Routing — right model for the right task
==================================================================
The core idea: not every question deserves a frontier model.
Routing is a cost-quality trade-off made PER REQUEST based on signals.

This file builds the concept in four layers, each one more realistic:

  Layer 1 — Rule-based routing       (no LLM needed, zero cost)
  Layer 2 — Classifier-based routing (one cheap LLM call decides)
  Layer 3 — Multi-signal routing     (complexity + intent + history depth)
  Layer 4 — LangGraph agent with     (routing baked into the graph as a node,
             conditional edges        model selection is auditable state)

After each layer you will understand ONE more dimension of why production
systems route the way they do.

Run: uv run python learn/23_conditional_llm_routing.py
Requires: GROQ_API_KEY in .env
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, Literal, TypedDict

import litellm
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

try:
    from learn._common import is_mock_mode, litellm_completion, print_primm_header
except ModuleNotFoundError:
    from _common import is_mock_mode, litellm_completion, print_primm_header

if is_mock_mode():
    _API_KEY = "mock-key"
    _GROQ_MODEL = "llama-3.3-70b-versatile"
else:
    from incident_intelligence.config import get_settings

    settings = get_settings()
    _API_KEY = settings.groq_api_key.get_secret_value()
    _GROQ_MODEL = settings.groq_model

# ============================================================================
# MODEL REGISTRY
# Every model in the system is declared once here.
# The rest of the code refers to tier names, never raw model strings.
# ============================================================================

@dataclass(frozen=True)
class ModelSpec:
    name: str           # human label
    litellm_id: str     # string passed to litellm.completion(model=...)
    input_per_m: float  # USD per million input tokens (approximate)
    output_per_m: float # USD per million output tokens
    context_window: int # max tokens the model can see
    strengths: list[str] = field(default_factory=list)


MODELS = {
    "nano": ModelSpec(
        name        = "allam-2-7b (Groq)",
        litellm_id  = "groq/allam-2-7b",
        input_per_m  = 0.05,
        output_per_m = 0.08,
        context_window = 4_096,
        strengths   = ["classification", "yes/no", "single-hop lookup", "routing"],
    ),
    "mid": ModelSpec(
        name        = "qwen3.8-27b (Groq)",
        litellm_id  = f"groq/{_GROQ_MODEL}",
        input_per_m  = 0.20,
        output_per_m = 0.40,
        context_window = 32_768,
        strengths   = ["summarisation", "comparison", "multi-step", "RAG answering"],
    ),
    # In a real system you'd add:
    # "frontier": ModelSpec("gpt-4o", "openai/gpt-4o", 2.50, 10.0, 128_000,
    #                       ["deep reasoning", "code", "long-context synthesis"]),
}

# For this demo, "frontier" maps to mid (same API key, illustrates the pattern)
MODELS["frontier"] = ModelSpec(
    name        = "qwen3.8-27b as frontier stand-in",
    litellm_id  = f"groq/{_GROQ_MODEL}",
    input_per_m  = 2.50,   # price shown as if it were GPT-4o for realism
    output_per_m = 10.0,
    context_window = 128_000,
    strengths   = ["deep reasoning", "multi-document synthesis", "runbook generation"],
)


def _call(tier: str, messages: list[dict], max_tokens: int = 300) -> dict[str, Any]:
    """Single entry point for all LLM calls. Returns answer + usage metadata."""
    spec = MODELS[tier]
    t0 = time.perf_counter()
    r = litellm_completion(
        model    = spec.litellm_id,
        messages = messages,
        api_key  = _API_KEY,
        max_tokens = max_tokens,
        temperature = 0,
    )
    elapsed = time.perf_counter() - t0
    content = r.choices[0].message.content or ""
    usage   = r.usage
    cost = (
        usage.prompt_tokens     / 1_000_000 * spec.input_per_m  +
        usage.completion_tokens / 1_000_000 * spec.output_per_m
    )
    return {
        "answer":   content,
        "tier":     tier,
        "model":    spec.name,
        "tokens":   usage.prompt_tokens + usage.completion_tokens,
        "cost_usd": cost,
        "latency_ms": round(elapsed * 1000),
    }


# ============================================================================
# LAYER 1 — RULE-BASED ROUTING  (zero LLM cost)
#
# When you can detect task type deterministically from the question text,
# you don't need a classifier at all. This is always the first check.
# ============================================================================

# Signals that strongly indicate a cheap model is sufficient
_CHEAP_PATTERNS = [
    r"\bhow (long|many|much|often)\b",   # quantitative lookup
    r"\bwhen (did|was)\b",               # timestamp lookup
    r"\bwhat (is|was|are|were) the\b",   # factual retrieval
    r"\blist (all|the|every)\b",         # enumeration
    r"\byes or no\b",                    # binary
    r"\bdid .+ (happen|occur|fail)\b",   # yes/no event
]

# Signals that require the frontier model
_FRONTIER_PATTERNS = [
    r"\bwhy (did|does|would)\b",         # causal reasoning
    r"\bhow (would|should|could) (you|we|i)\b",  # planning
    r"\bdesign\b|\barchitect\b",         # system design
    r"\broot cause analys",              # deep investigation
    r"\bcompare .+ and .+\b",            # multi-document comparison
    r"\bwrite (a|an|the) runbook\b",     # generation task
    r"\bwhat (pattern|trend|lesson)\b",  # synthesis across documents
    r"\bpredict\b|\bforecast\b",         # inference beyond context
]


def rule_based_tier(question: str) -> str | None:
    """
    Returns 'nano', 'frontier', or None (inconclusive — use classifier).
    Cost: zero tokens.
    """
    q = question.lower()
    if any(re.search(p, q) for p in _CHEAP_PATTERNS):
        return "nano"
    if any(re.search(p, q) for p in _FRONTIER_PATTERNS):
        return "frontier"
    return None   # inconclusive — fall through to classifier


# ============================================================================
# LAYER 2 — CLASSIFIER-BASED ROUTING  (one cheap LLM call)
#
# When rules are inconclusive, ask the cheapest model to classify.
# The classifier prompt is tight: it outputs exactly one token.
# ============================================================================

_CLASSIFIER_PROMPT = """\
Classify this SRE question into exactly one tier.

nano     = factual lookup, yes/no, single-hop, counting
mid      = summarisation, 2-3 step reasoning, comparison
frontier = deep causal analysis, system design, runbook generation, root cause

Respond with exactly one word: nano, mid, or frontier.

Question: {question}"""


def classifier_tier(question: str) -> str:
    """Cost: ~20 tokens on the cheapest model."""
    if is_mock_mode():
        q = question.lower()
        if any(w in q for w in ("why", "design", "runbook", "root cause", "compare")):
            return "frontier" if "design" in q or "why" in q or "root cause" in q else "mid"
        return "nano"
    r = litellm_completion(
        model      = MODELS["nano"].litellm_id,
        messages   = [{"role": "user", "content": _CLASSIFIER_PROMPT.format(question=question)}],
        api_key    = _API_KEY,
        max_tokens = 3,
        temperature= 0,
    )
    label = (r.choices[0].message.content or "mid").strip().lower().split()[0]
    return label if label in MODELS else "mid"


# ============================================================================
# LAYER 3 — MULTI-SIGNAL ROUTING
#
# Real systems combine several signals, not just one:
#
#   Signal 1: rule-based pattern match  (cheapest, deterministic)
#   Signal 2: LLM classifier            (cheap, handles ambiguous cases)
#   Signal 3: conversation depth        (long history → more context needed)
#   Signal 4: explicit user hint        ("quick answer" vs "thorough analysis")
#   Signal 5: incident severity         (SEV-1 questions warrant better model)
#
# The router aggregates these into a final tier decision.
# ============================================================================

@dataclass
class RoutingSignals:
    question:         str
    history_turns:    int   = 0     # number of prior turns in this conversation
    incident_sev:     str   = ""    # e.g. "SEV-1" detected in question
    user_hint:        str   = ""    # e.g. "quick answer" or "thorough analysis"


@dataclass
class RoutingDecision:
    tier:        str
    reason:      str
    signals_hit: list[str] = field(default_factory=list)


def multi_signal_route(signals: RoutingSignals) -> RoutingDecision:
    """
    Aggregate multiple signals into one tier decision.
    Each signal can UPGRADE the tier (never downgrade a confirmed upgrade).
    """
    tier = "nano"       # start cheap
    reasons: list[str] = []

    # --- Signal 1: explicit user hint ---
    hint = signals.user_hint.lower()
    if "thorough" in hint or "detailed" in hint or "full analysis" in hint:
        tier = "frontier"
        reasons.append("user requested thorough analysis")
    elif "quick" in hint or "brief" in hint or "one line" in hint:
        reasons.append("user requested brief answer -> keeping nano")
        # tier stays nano

    # --- Signal 2: incident severity ---
    if "SEV-1" in signals.incident_sev.upper():
        tier = max(tier, "frontier", key=lambda t: ["nano", "mid", "frontier"].index(t))
        reasons.append("SEV-1 incident -> upgrade to frontier")

    # --- Signal 3: conversation depth ---
    # Long conversations have accumulated context that mid/frontier handles better
    if signals.history_turns >= 5:
        upgrade = "mid" if tier == "nano" else tier
        if upgrade != tier:
            reasons.append(f"deep conversation ({signals.history_turns} turns) -> upgrade to mid")
            tier = upgrade

    # --- Signal 4: rule-based pattern on the question ---
    rule_tier = rule_based_tier(signals.question)
    if rule_tier == "frontier" and tier != "frontier":
        tier = "frontier"
        reasons.append("frontier pattern matched in question")
    elif rule_tier == "nano" and not reasons:
        reasons.append("cheap pattern matched -> stays nano")
    elif rule_tier is None:
        # --- Signal 5: LLM classifier (only reached when rules are inconclusive) ---
        classified = classifier_tier(signals.question)
        if ["nano","mid","frontier"].index(classified) > ["nano","mid","frontier"].index(tier):
            tier = classified
            reasons.append(f"LLM classifier -> {classified}")
        else:
            reasons.append(f"LLM classifier -> {classified} (no upgrade needed)")

    return RoutingDecision(
        tier        = tier,
        reason      = "; ".join(reasons) if reasons else "default nano",
        signals_hit = reasons,
    )


# ============================================================================
# LAYER 4 — LANGGRAPH AGENT WITH ROUTING NODE
#
# In an agent graph, routing is a first-class node — not hidden inside a
# function. This makes the decision visible in traces (LangSmith / OTel)
# and testable in isolation.
#
# Graph shape:
#
#   START
#     |
#   route_node       <- decides tier, writes it into state
#     |
#   answer_node      <- reads tier from state, calls that model
#     |
#   END
#
# For a full agent (with tool calls) you would add tool_node and loop back,
# but the routing pattern stays the same: route_node runs ONCE at the start.
# ============================================================================

class AgentState(TypedDict):
    messages:    Annotated[list[BaseMessage], add_messages]
    question:    str
    tier:        str           # set by route_node, read by answer_node
    routing_reason: str
    answer:      str
    tokens_used: int
    cost_usd:    float


def route_node(state: AgentState) -> AgentState:
    """
    Routing node: inspect the question and conversation history,
    decide which model tier to use, write the decision into state.
    No LLM call happens here unless rules are inconclusive.
    """
    question = state["question"]
    history_turns = len([m for m in state["messages"] if isinstance(m, HumanMessage)])

    # Extract SEV level from question if mentioned
    sev_match = re.search(r"SEV-\d", question, re.IGNORECASE)
    sev = sev_match.group(0).upper() if sev_match else ""

    signals = RoutingSignals(
        question      = question,
        history_turns = history_turns,
        incident_sev  = sev,
        user_hint     = "",   # could be extracted from latest message metadata
    )

    decision = multi_signal_route(signals)

    print(f"  [route_node] tier={decision.tier}  reason: {decision.reason}")

    return {
        "tier":           decision.tier,
        "routing_reason": decision.reason,
    }


def answer_node(state: AgentState) -> AgentState:
    """
    Answer node: use the tier chosen by route_node to call the right model.
    """
    tier     = state.get("tier", "mid")
    spec     = MODELS[tier]
    question = state["question"]

    # Build context from prior messages (short-term memory)
    history = [
        {"role": "user" if isinstance(m, HumanMessage) else "assistant",
         "content": m.content}
        for m in state["messages"]
        if isinstance(m, (HumanMessage, AIMessage)) and m.content
    ]

    messages = [
        {"role": "system", "content":
            "You are a senior SRE incident analyst. "
            "Answer concisely and accurately. "
            "Cite incident IDs when referencing specific events."
        },
        *history,
        {"role": "user", "content": question},
    ]

    result = _call(tier, messages, max_tokens=400)
    safe_answer = result["answer"].encode("ascii", "replace").decode("ascii")

    print(f"  [answer_node] model={spec.name}  tokens={result['tokens']}  cost=${result['cost_usd']:.6f}  latency={result['latency_ms']}ms")

    return {
        "answer":      safe_answer,
        "tokens_used": result["tokens"],
        "cost_usd":    result["cost_usd"],
        "messages":    [AIMessage(content=safe_answer)],
    }


def build_routing_agent():
    graph = StateGraph(AgentState)
    graph.add_node("route",  route_node)
    graph.add_node("answer", answer_node)
    graph.set_entry_point("route")
    graph.add_edge("route", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


# ============================================================================
# DEMO
# ============================================================================

INCIDENT_CONTEXT = """\
INC-1001 (SEV-1): Customer API latency spike. HikariCP pool exhausted after
v4.18.2 added unindexed JPA query on customer_sessions (18.4 M rows). Duration
46 min. Fix: rollback + composite index.

INC-1002 (SEV-2): Kafka consumer lag. Rebalance storm after broker partition
increase. Duration 2 hours. Fix: session timeout tuning + idempotency key.

INC-1003 (SEV-2): Redis cache stampede. Bulk TTL expiry triggered thundering-
herd spike on auth-service. Fix: jitter TTLs, probabilistic early expiration.
"""

TEST_QUESTIONS = [
    # (question, expected_tier, reason)
    ("How long did INC-1001 last?",
     "nano",
     "factual single-hop lookup"),

    ("List all SEV-2 incidents.",
     "nano",
     "enumeration"),

    ("Summarise the root causes of INC-1001 and INC-1002.",
     "mid",
     "comparison / summarisation"),

    ("Why did the HikariCP pool exhaust and what structural changes prevent recurrence?",
     "frontier",
     "causal + design reasoning"),

    ("Design a runbook for connection pool exhaustion incidents.",
     "frontier",
     "generation task"),

    ("Did INC-1003 affect customer-api?",
     "nano",
     "yes/no factual"),
]


def _sep(label: str) -> None:
    print(f"\n{'='*65}")
    print(label)
    print('='*65)


if __name__ == "__main__":
    print_primm_header(
        title="23 — Conditional LLM Routing (4 Progressive Layers)",
        subgoals=[
            "Apply zero-token regex rules for obvious nano/frontier queries",
            "Fall back to a tiny classifier only when rules return None",
            "Aggregate signals (history, severity, user hint) inside a LangGraph node",
        ],
        predict_questions=[
            "Why should Layer 1 rules run BEFORE the Layer 2 LLM classifier?",
            "How does incident_sev='SEV-1' override a simple rule match in Layer 3?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: deterministic multi-layer routing]\n")

    # -------------------------------------------------------------------------
    # Layer 1: show rules alone (zero LLM cost)
    # -------------------------------------------------------------------------
    _sep("LAYER 1 — Rule-Based Routing (zero tokens)")
    for q, expected, reason in TEST_QUESTIONS:
        rule = rule_based_tier(q)
        match = "OK" if rule == expected or rule is None else "DIFF"
        print(f"  [{match}] rule={str(rule):8s}  expected={expected:8s}  '{q[:55]}'")

    # -------------------------------------------------------------------------
    # Layer 2: classifier on the inconclusive ones
    # -------------------------------------------------------------------------
    _sep("LAYER 2 — Classifier (cheap model, ~20 tokens each)")
    inconclusive = [(q, exp) for q, exp, _ in TEST_QUESTIONS if rule_based_tier(q) is None]
    total_tokens = 0
    for q, expected in inconclusive:
        t0 = time.perf_counter()
        classified = classifier_tier(q)
        elapsed = round((time.perf_counter() - t0) * 1000)
        # classifier costs ~20 tokens; real cost negligible
        total_tokens += 20
        match = "OK" if classified == expected else "DIFF"
        print(f"  [{match}] classified={classified:8s}  expected={expected:8s}  '{q[:50]}'  ({elapsed}ms)")
    print(f"\n  Total estimated classifier tokens: ~{total_tokens}")

    # -------------------------------------------------------------------------
    # Layer 3: multi-signal routing — show how each signal changes the decision
    # -------------------------------------------------------------------------
    _sep("LAYER 3 — Multi-Signal Routing")

    scenarios = [
        RoutingSignals("How long did INC-1001 last?"),
        RoutingSignals("How long did INC-1001 last?", user_hint="thorough analysis"),
        RoutingSignals("How long did INC-1001 last?", incident_sev="SEV-1"),
        RoutingSignals("How long did INC-1001 last?", history_turns=6),
        RoutingSignals("Why did the HikariCP pool exhaust?"),
        RoutingSignals("Design a runbook for pool exhaustion."),
    ]

    for s in scenarios:
        d = multi_signal_route(s)
        print(f"\n  Q: '{s.question[:50]}'")
        print(f"     hint='{s.user_hint}'  sev='{s.incident_sev}'  turns={s.history_turns}")
        print(f"     -> tier={d.tier}  ({d.reason})")

    # -------------------------------------------------------------------------
    # Layer 4: LangGraph agent — routing is a node, decision is in state
    # -------------------------------------------------------------------------
    _sep("LAYER 4 — LangGraph Agent with Routing Node")

    agent = build_routing_agent()
    total_cost = 0.0

    for q, expected, reason in TEST_QUESTIONS:
        print(f"\n  Q: '{q[:60]}'  (expected={expected})")
        result = agent.invoke({
            "messages":       [HumanMessage(content=q)],
            "question":       q,
            "tier":           "",
            "routing_reason": "",
            "answer":         "",
            "tokens_used":    0,
            "cost_usd":       0.0,
        })
        total_cost += result["cost_usd"]
        tier_match = "OK" if result["tier"] == expected else "DIFF"
        print(f"  [{tier_match}] answer: {result['answer'][:100]}")

    print(f"\n  Total session cost: ${total_cost:.6f}")
    print(f"  (Compare: routing every question to frontier would cost "
          f"~${len(TEST_QUESTIONS) * 400 / 1_000_000 * MODELS['frontier'].output_per_m:.6f} "
          f"in output tokens alone)")

    # -------------------------------------------------------------------------
    # Summary: the mental model
    # -------------------------------------------------------------------------
    _sep("MENTAL MODEL — When to use which tier")
    print("""
  NANO (8B, $0.05-0.08/M)
    Use for:  factual lookup, yes/no, counting, single-hop retrieval
    Rule:     question matches a cheap regex pattern
    Why fast: small model, low latency, often <100ms on Groq

  MID (27-70B, $0.20-0.60/M)
    Use for:  summarisation, 2-3 step reasoning, comparison, RAG answering
    Rule:     classifier says "mid" OR history > 5 turns
    Why:      needs reading comprehension but not planning

  FRONTIER (70B+ or GPT-4 class, $2-15/M)
    Use for:  causal analysis, system design, runbook generation,
              multi-document synthesis, root cause chains
    Rule:     frontier regex OR SEV-1 incident OR user asked for thorough analysis
    Why:      requires genuine multi-step reasoning across many facts

  ROUTING COST:
    Rule check   = 0 tokens
    Classifier   = ~20 tokens on nano = ~$0.000001
    Total overhead per request: negligible vs. savings on the answer call.
""")
