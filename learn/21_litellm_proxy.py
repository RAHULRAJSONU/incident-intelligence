"""
CONCEPT: LiteLLM Proxy
========================
LiteLLM Proxy is an OpenAI-compatible HTTP server that sits in front of
every LLM provider. Any code that speaks the OpenAI API (LangChain, curl,
your app) can point at it without change.

What the proxy gives you:
  - Single API key for your app (proxy holds real provider keys)
  - Unified cost tracking + budget enforcement
  - Automatic fallback / load-balancing across models
  - Rate limiting per user/team
  - Request/response logging and audit trail

ARCHITECTURE:
  Your App
    │  POST /chat/completions  (OpenAI format)
    ▼
  LiteLLM Proxy  (localhost:4000)
    ├── Groq     (llama-3.3-70b)
    ├── OpenAI   (gpt-4o-mini)
    └── Bedrock  (nova-micro)

This file has two parts:
  A) Start a local proxy server in-process (for learning — no Docker needed)
  B) Call the proxy from your app exactly like OpenAI

Run:  uv run python learn/21_litellm_proxy.py
Requires: GROQ_API_KEY in .env  |  pip install litellm[proxy] fastapi uvicorn
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# PART A — PROXY CONFIGURATION
# (In production this lives in a litellm_config.yaml, run as a container)
# ---------------------------------------------------------------------------

PROXY_CONFIG = {
    # Every model the proxy exposes, with its real provider routing.
    # Clients use the alias ("incident-fast", "incident-smart") —
    # they never know which provider is behind it.
    "model_list": [
        {
            "model_name": "incident-fast",          # alias clients use
            "litellm_params": {
                "model":   "groq/allam-2-7b",        # real provider/model
                "api_key": "os.environ/GROQ_API_KEY",
            },
        },
        {
            "model_name": "incident-smart",
            "litellm_params": {
                "model":   "groq/qwen/qwen3.8-27b",
                "api_key": "os.environ/GROQ_API_KEY",
            },
        },
    ],
    # Budget enforcement — proxy rejects calls once spend limit is hit
    "litellm_settings": {
        "max_budget": 5.0,          # USD hard cap across all requests
        "budget_duration": "1d",    # reset daily
        "success_callback": [],     # add "langsmith" to auto-log to LangSmith
        "failure_callback": [],
    },
    # Router strategy: "least-busy" / "latency-based" / "usage-based-routing"
    "router_settings": {
        "routing_strategy": "latency-based-routing",
        "num_retries": 3,
        "fallbacks": [
            {"incident-smart": ["incident-fast"]},  # degrade gracefully
        ],
    },
}

# ---------------------------------------------------------------------------
# PART B — CALLING THE PROXY FROM YOUR APPLICATION
#
# The proxy is OpenAI-compatible, so you use the openai client or any
# LangChain model pointed at the proxy base_url.
# ---------------------------------------------------------------------------

import os
import threading
import time
from openai import OpenAI
from langchain_openai import ChatOpenAI

try:
    from learn._common import is_mock_mode, litellm_completion, print_primm_header
except ModuleNotFoundError:
    from _common import is_mock_mode, litellm_completion, print_primm_header

if is_mock_mode():
    GROQ_MODEL = "llama-3.3-70b-versatile"
    API_KEY = "mock-key"
else:
    from incident_intelligence.config import get_settings

    settings = get_settings()
    GROQ_MODEL = settings.groq_model
    API_KEY = settings.groq_api_key.get_secret_value()
    os.environ.setdefault("GROQ_API_KEY", API_KEY)


def demo_direct_litellm_as_proxy() -> None:
    """
    When a real proxy server isn't running, litellm_completion() with
    custom_llm_provider behaves like the proxy SDK — same interface,
    same unified cost tracking, same fallback logic.

    In production you'd point openai.base_url = "http://proxy:4000"
    """
    print("=== LiteLLM as local proxy (no server needed for demo) ===")

    # Simulate a "proxy" call — same code works against real proxy or direct
    response = litellm_completion(
        model=f"groq/{GROQ_MODEL}",
        messages=[
            {"role": "system", "content": "You are a concise SRE assistant."},
            {"role": "user",   "content": "What is exponential backoff in one sentence?"},
        ],
        api_key=API_KEY,
        max_tokens=60,
        temperature=0,
        # In a real proxy deployment you'd instead pass:
        # base_url="http://localhost:4000",
        # api_key="sk-proxy-key",   # proxy's virtual key
    )

    print(f"  Answer : {response.choices[0].message.content.strip()}")
    print(f"  Tokens : {response.usage.prompt_tokens}p + {response.usage.completion_tokens}c")
    print(f"  Model  : {response.model}")


def demo_langchain_via_proxy_config() -> None:
    """
    Show how to point a LangChain ChatOpenAI at a LiteLLM proxy.
    When the proxy is running, change base_url to 'http://localhost:4000'.
    """
    print("\n=== LangChain -> LiteLLM Proxy (config demo) ===")

    # This is the production pattern - your app never imports groq or anthropic.
    # It only knows the proxy URL and a virtual API key.
    proxy_client = ChatOpenAI(
        base_url="http://localhost:4000",    # proxy address
        api_key="sk-your-proxy-virtual-key", # proxy issues these per team
        model="incident-smart",              # proxy alias
        max_tokens=100,
        temperature=0,
    )

    print("  ChatOpenAI configured to point at proxy:")
    print("    base_url : http://localhost:4000")
    print("    model    : incident-smart  (proxy alias for qwen3.8-27b)")
    print("  (Actual call skipped - proxy server not running in this demo)")
    print("  To start proxy: litellm --config litellm_config.yaml --port 4000")


def demo_proxy_config_yaml() -> None:
    """Print the litellm_config.yaml that sets up this proxy in production."""
    print("\n=== litellm_config.yaml (save this, run: litellm --config litellm_config.yaml) ===")
    yaml_content = """\
model_list:
  - model_name: incident-fast
    litellm_params:
      model: groq/allam-2-7b
      api_key: os.environ/GROQ_API_KEY

  - model_name: incident-smart
    litellm_params:
      model: groq/qwen/qwen3.8-27b
      api_key: os.environ/GROQ_API_KEY

litellm_settings:
  max_budget: 5.0            # USD hard cap
  budget_duration: 1d        # reset daily
  success_callback:
    - langsmith              # auto-trace every request in LangSmith

router_settings:
  routing_strategy: latency-based-routing
  num_retries: 3
  fallbacks:
    - incident-smart:
        - incident-fast      # degrade to fast model on smart model failure

# Virtual keys (team budgets):
# litellm --config litellm_config.yaml
# POST /key/generate  {"max_budget": 1.0, "metadata": {"team": "sre"}}
"""
    print(yaml_content)


def demo_virtual_keys_and_budgets() -> None:
    """
    Explain the virtual key model — central to cost control in multi-team orgs.
    """
    print("=== Virtual Keys & Per-Team Budgets ===")
    print("""
  LiteLLM Proxy issues virtual API keys that map to real provider keys.
  Each virtual key can have:
    - max_budget: 10.00 USD          (hard spend cap)
    - budget_duration: 1d             (rolling window)
    - allowed_models: [incident-fast] (restrict to cheap tier)
    - metadata: {team: "sre"}         (audit attribution)

  Flow:
    SRE team  -> sk-sre-team-abc  -> proxy -> Groq (incident-smart)
    QA team   -> sk-qa-team-def   -> proxy -> Groq (incident-fast only, $1/day cap)
    CI/CD     -> sk-ci-xyz        -> proxy -> Groq (incident-fast, 100 req/hour)

  The app code never changes. Only the virtual key and proxy config change.
  This is the standard pattern for cost control in multi-team AI platforms.
""")


# ---------------------------------------------------------------------------
# INTERVIEW TALKING POINTS
# ---------------------------------------------------------------------------

INTERVIEW_NOTES = """
LiteLLM Proxy — Interview Talking Points
-----------------------------------------
1. What problem does it solve?
   Provider lock-in + scattered API keys + no unified cost visibility.
   Each team was importing groq, anthropic, openai separately and tracking
   costs in spreadsheets. The proxy centralises all of that.

2. How does your app connect to it?
   base_url="http://proxy:4000", api_key="sk-virtual-key".
   It speaks the OpenAI REST API, so ANY OpenAI-compatible client works.

3. How does it enforce budgets?
   Virtual keys have max_budget + budget_duration. The proxy tracks spend
   per key in its database (SQLite locally, PostgreSQL in prod) and returns
   429 Budget Exceeded when the limit is hit.

4. How does fallback work?
   The proxy's router strategy (latency-based, least-busy) picks which model
   instance to use. If the primary fails, it tries the fallbacks list.
   Your app sees one success response — the failover is invisible.

5. How does it integrate with observability?
   success_callback: [langsmith, otel]  — every request gets traced
   automatically. No code change in your app.
"""


if __name__ == "__main__":
    print_primm_header(
        title="21 — LiteLLM Proxy & Team Virtual Keys",
        subgoals=[
            "Call models through a provider-agnostic OpenAI-compatible proxy layer",
            "Point ChatOpenAI at the proxy base_url + virtual API key",
            "Configure YAML budgets, latency routing, and provider fallbacks",
        ],
        predict_questions=[
            "Why does pointing ChatOpenAI at base_url='http://proxy:4000' eliminate vendor SDK coupling?",
            "Where are virtual key spend caps enforced — in the app or at the proxy?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: local proxy call simulated]\n")
    demo_direct_litellm_as_proxy()
    demo_langchain_via_proxy_config()
    demo_proxy_config_yaml()
    demo_virtual_keys_and_budgets()
    print(INTERVIEW_NOTES)
