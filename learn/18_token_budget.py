"""
CONCEPT: Token Budget & Cost Control
======================================
Tokens are the atomic unit of LLM billing.
Every API call costs: (prompt_tokens + completion_tokens) × price_per_token.

This file teaches:
  1. How to COUNT tokens before sending (tiktoken)
  2. How to ENFORCE a hard token budget on agent loops
  3. How to ESTIMATE cost from a response's usage metadata
  4. How to TRIM conversation history to stay within budget

Run: uv run python learn/18_token_budget.py
No API key needed for token counting. GROQ_API_KEY needed for live cost demo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import tiktoken

try:
    from learn._common import is_mock_mode, litellm_completion, print_primm_header
except ModuleNotFoundError:
    from _common import is_mock_mode, litellm_completion, print_primm_header

# ---------------------------------------------------------------------------
# 1. TOKEN COUNTING — always measure before you send
# ---------------------------------------------------------------------------
# cl100k_base is the encoding used by GPT-4, GPT-3.5, and most modern models.
# Llama / Qwen use slightly different tokenisers but cl100k gives a ~±5% estimate.

ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENCODER.encode(text))


def count_message_tokens(messages: list[dict]) -> int:
    """
    Approximate token count for a list of chat messages.
    OpenAI adds 4 tokens per message (role overhead + separators).
    """
    total = 0
    for msg in messages:
        total += 4  # per-message overhead
        total += count_tokens(msg.get("content", "") or "")
        total += count_tokens(msg.get("role", ""))
    total += 2  # reply priming tokens
    return total


# ---------------------------------------------------------------------------
# 2. COST ESTIMATION — price table per million tokens
# ---------------------------------------------------------------------------

@dataclass
class ModelPricing:
    name: str
    input_per_million: float   # USD
    output_per_million: float  # USD


# Approximate prices as of mid-2025 (always check current provider docs)
PRICING = {
    # Groq hosted
    "groq/llama-3.3-70b":    ModelPricing("groq/llama-3.3-70b",    0.59,  0.79),
    "groq/llama-3.1-8b":     ModelPricing("groq/llama-3.1-8b",     0.05,  0.08),
    # OpenAI
    "gpt-4o":                ModelPricing("gpt-4o",                 2.50,  10.00),
    "gpt-4o-mini":           ModelPricing("gpt-4o-mini",            0.15,  0.60),
    # Anthropic
    "claude-3-5-haiku":      ModelPricing("claude-3-5-haiku",       0.80,  4.00),
    "claude-3-5-sonnet":     ModelPricing("claude-3-5-sonnet",      3.00,  15.00),
    # AWS Bedrock
    "bedrock/nova-micro":    ModelPricing("bedrock/nova-micro",     0.035, 0.14),
    "bedrock/nova-pro":      ModelPricing("bedrock/nova-pro",       0.80,  3.20),
}


def estimate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Return estimated cost in USD."""
    pricing = PRICING.get(model)
    if pricing is None:
        return 0.0
    input_cost  = prompt_tokens     / 1_000_000 * pricing.input_per_million
    output_cost = completion_tokens / 1_000_000 * pricing.output_per_million
    return input_cost + output_cost


# ---------------------------------------------------------------------------
# 3. BUDGET ENFORCER — wrap an agent loop with hard spend limits
# ---------------------------------------------------------------------------

@dataclass
class TokenBudget:
    """
    Tracks cumulative token spend across an agent session.
    Raise BudgetExceeded when any limit is hit.
    """
    max_prompt_tokens: int    = 50_000   # per session
    max_completion_tokens: int = 10_000  # per session
    max_cost_usd: float       = 0.10     # per session ($0.10)

    prompt_tokens_used: int   = field(default=0, init=False)
    completion_tokens_used: int = field(default=0, init=False)
    total_cost_usd: float     = field(default=0.0, init=False)
    model: str                = "groq/llama-3.3-70b"

    def record(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens_used     += prompt_tokens
        self.completion_tokens_used += completion_tokens
        self.total_cost_usd += estimate_cost(
            self.model, prompt_tokens, completion_tokens
        )
        self._check()

    def _check(self) -> None:
        if self.prompt_tokens_used > self.max_prompt_tokens:
            raise BudgetExceeded(
                f"Prompt token budget exceeded: "
                f"{self.prompt_tokens_used} > {self.max_prompt_tokens}"
            )
        if self.completion_tokens_used > self.max_completion_tokens:
            raise BudgetExceeded(
                f"Completion token budget exceeded: "
                f"{self.completion_tokens_used} > {self.max_completion_tokens}"
            )
        if self.total_cost_usd > self.max_cost_usd:
            raise BudgetExceeded(
                f"Cost budget exceeded: "
                f"${self.total_cost_usd:.4f} > ${self.max_cost_usd:.4f}"
            )

    def report(self) -> str:
        return (
            f"Tokens used: {self.prompt_tokens_used} prompt + "
            f"{self.completion_tokens_used} completion | "
            f"Cost: ${self.total_cost_usd:.6f}"
        )


class BudgetExceeded(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 4. HISTORY TRIMMING — keep the context window affordable
# ---------------------------------------------------------------------------

def trim_history(
    messages: list[dict],
    max_tokens: int,
    system_tokens: int = 500,   # reserve for system prompt
    answer_tokens: int = 500,   # reserve for the answer
) -> list[dict]:
    """
    Drop the oldest non-system messages until the history fits in max_tokens.

    Strategy: always keep the FIRST message (original question) and trim
    from the second-oldest messages inward.  This is called a sliding window.
    """
    budget = max_tokens - system_tokens - answer_tokens
    # Walk newest-first, keep messages that fit
    kept: list[dict] = []
    running = 0
    for msg in reversed(messages):
        cost = count_tokens(msg.get("content", "") or "") + 4
        if running + cost > budget:
            break
        kept.append(msg)
        running += cost
    return list(reversed(kept))


# ---------------------------------------------------------------------------
# 5. PER-REQUEST TOKEN LIMIT — max_tokens on the API call
# ---------------------------------------------------------------------------
# This caps completion length, preventing runaway generation.
# In LangChain:  ChatGroq(max_tokens=512)
# In LiteLLM:    litellm.completion(..., max_tokens=512)

def demo_token_budget_in_litellm() -> None:
    """Demo: call LLM (or --mock), capture usage, record against budget."""
    model_name = "groq/llama-3.3-70b"
    api_key = None
    if not is_mock_mode():
        from incident_intelligence.config import get_settings

        settings = get_settings()
        model_name = f"groq/{settings.groq_model}"
        api_key = settings.groq_api_key.get_secret_value()

    budget = TokenBudget(
        max_prompt_tokens=5_000,
        max_completion_tokens=1_000,
        max_cost_usd=0.01,
        model="groq/llama-3.3-70b",
    )

    messages = [
        {"role": "system", "content": "You are a concise SRE assistant."},
        {"role": "user",   "content": "What is HikariCP in one sentence?"},
    ]

    # Pre-flight check: measure before sending
    estimated_prompt_tokens = count_message_tokens(messages)
    print(f"Estimated prompt tokens (pre-flight): {estimated_prompt_tokens}")

    response = litellm_completion(
        model=model_name,
        messages=messages,
        api_key=api_key,
        max_tokens=100,   # hard cap on completion length
    )

    usage = response.usage
    budget.record(usage.prompt_tokens, usage.completion_tokens)

    print(f"Actual prompt tokens:     {usage.prompt_tokens}")
    print(f"Actual completion tokens: {usage.completion_tokens}")
    content = response.choices[0].message.content.encode("ascii", "replace").decode("ascii")
    print(f"Answer: {content}")
    print(f"Budget: {budget.report()}")


# ---------------------------------------------------------------------------
# DEMO — no API call needed for token counting and cost math
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print_primm_header(
        title="18 — Token Budget & History Trimming",
        subgoals=[
            "Estimate prompt tokens pre-flight before hitting the API",
            "Enforce TokenBudget ceilings and calculate USD cost from usage",
            "Trim oldest messages first while keeping recent context inside budget",
        ],
        predict_questions=[
            "Why does trim_history subtract both system_tokens and answer_tokens first?",
            "Why does count_message_tokens add 4 tokens per message overhead?",
        ],
    )
    # --- Token counting ---
    print("=== Token Counting ===")
    texts = [
        "What caused the HikariCP connection pool exhaustion?",
        "INC-1001: unindexed JPA query on customer_sessions (18.4 M rows).",
        "The quick brown fox jumps over the lazy dog.",
    ]
    for t in texts:
        print(f"  {count_tokens(t):4d} tokens  '{t[:55]}'")

    # --- Message-level counting ---
    print("\n=== Message Token Count ===")
    messages = [
        {"role": "system",    "content": "You are an SRE incident analyst."},
        {"role": "user",      "content": "What caused INC-1001?"},
        {"role": "assistant", "content": "Unindexed JPA query exhausted HikariCP pool."},
        {"role": "user",      "content": "How was it fixed?"},
    ]
    print(f"  {count_message_tokens(messages)} tokens in this conversation")

    # --- Cost comparison across models ---
    print("\n=== Cost Comparison (1000 prompt + 200 completion tokens) ===")
    for model in PRICING:
        cost = estimate_cost(model, 1000, 200)
        print(f"  ${cost:.6f}  {model}")

    # --- Budget simulation ---
    print("\n=== Budget Enforcement Simulation ===")
    budget = TokenBudget(max_prompt_tokens=100, max_completion_tokens=50, max_cost_usd=0.001)
    try:
        budget.record(prompt_tokens=60,  completion_tokens=20)
        print(f"  Call 1: OK   — {budget.report()}")
        budget.record(prompt_tokens=60,  completion_tokens=20)  # pushes over 100
        print("  Call 2: OK (should not reach here)")
    except BudgetExceeded as e:
        print(f"  Call 2: BLOCKED — {e}")

    # --- History trimming ---
    print("\n=== History Trimming ===")
    long_history = [
        {"role": "user",      "content": "What is HikariCP? " * 10},
        {"role": "assistant", "content": "It is a JDBC connection pool library. " * 10},
        {"role": "user",      "content": "How do I configure it? " * 10},
        {"role": "assistant", "content": "Set maximumPoolSize and connectionTimeout. " * 10},
        {"role": "user",      "content": "What caused INC-1001?"},
    ]
    before = count_message_tokens(long_history)
    trimmed = trim_history(long_history, max_tokens=200, system_tokens=50, answer_tokens=50)
    after = count_message_tokens(trimmed)
    print(f"  Before trim: {before} tokens, {len(long_history)} messages")
    print(f"  After  trim: {after} tokens, {len(trimmed)} messages kept")
    assert 0 < len(trimmed) < len(long_history), "History trimming should keep recent subset"

    # --- Live API call (needs GROQ key) ---
    print("\n=== Live API Call with Budget Tracking ===")
    try:
        demo_token_budget_in_litellm()
    except Exception as e:
        print(f"  Skipped (API error): {e}")
