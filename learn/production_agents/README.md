# Production Agents (Modular Split)

Replaces the legacy 1,197-line `28_production_agents.py` monolith with three focused, offline-runnable modules:

1. [01_tracing_and_budgets.py](file:///C:/ws/incident-intelligence/learn/production_agents/01_tracing_and_budgets.py) — LangSmith spans & `AgentBudget` (`max_tool_calls`, `max_tokens_out`, `deadline_secs`, jittered retries).
2. [02_failure_resilience.py](file:///C:/ws/incident-intelligence/learn/production_agents/02_failure_resilience.py) — 8 production failure guards: fallbacks, deadlines, safe output truncation, versioned `TTLCache`, partial fan-out merge, `InputGuard`, loop cap, cold-start registry.
3. [03_production_server.py](file:///C:/ws/incident-intelligence/learn/production_agents/03_production_server.py) — `ProductionAgentServer` & `ProductionTriageAgent` harness runnable in `--mock` mode.

```bash
uv run python -m learn.production_agents.01_tracing_and_budgets --mock
uv run python -m learn.production_agents.02_failure_resilience --mock
uv run python -m learn.production_agents.03_production_server --mock
```
