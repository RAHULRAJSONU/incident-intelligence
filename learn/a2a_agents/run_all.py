"""
Starts all five A2A agents in separate processes, then drives test queries
through the orchestrator exactly as a real client would.

HOW THIS DIFFERS FROM distributed_agents/run_all.py
  - Every agent is a real A2A server (AgentCard at /.well-known/agent-card.json)
  - The orchestrator discovers agents by fetching their AgentCards, not a port map
  - Communication uses a2a-sdk SendMessageRequest / StreamResponse, not custom JSON
  - The wire format is the A2A spec, so any A2A client (ADK, LangGraph, Cursor)
    could talk to these agents without any code changes

Run:
  cd c:\ws\incident-intelligence
  $env:PYTHONPATH = "src"
  $env:PYTHONIOENCODING = "utf-8"
  python -m learn.a2a_agents.run_all
"""
from __future__ import annotations

import asyncio
import multiprocessing
import sys
import time

import httpx

from .shared import PORTS


# ---------------------------------------------------------------------------
# Process targets
# ---------------------------------------------------------------------------

def _run_triage():
    import os; os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    from .triage_agent import CARD, TriageExecutor
    from .agent_factory import run_agent
    run_agent(CARD, TriageExecutor(), PORTS["triage"])

def _run_rootcause():
    import os; os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    from .rootcause_agent import CARD, RootCauseExecutor
    from .agent_factory import run_agent
    run_agent(CARD, RootCauseExecutor(), PORTS["root-cause"])

def _run_remediation():
    import os; os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    from .remediation_agent import CARD, RemediationExecutor
    from .agent_factory import run_agent
    run_agent(CARD, RemediationExecutor(), PORTS["remediation"])

def _run_runbook():
    import os; os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    from .runbook_agent import CARD, RunbookExecutor
    from .agent_factory import run_agent
    run_agent(CARD, RunbookExecutor(), PORTS["runbook"])

def _run_orchestrator():
    import os; os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    import uvicorn
    from .orchestrator import build_orchestrator
    uvicorn.run(
        build_orchestrator(),
        host="127.0.0.1",
        port=PORTS["orchestrator"],
        log_level="warning",
    )


# ---------------------------------------------------------------------------
# Readiness probes
# ---------------------------------------------------------------------------

async def _wait_for(name: str, port: int, path: str, timeout: float = 25.0) -> bool:
    url      = f"http://127.0.0.1:{port}{path}"
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient() as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(url, timeout=1.5)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            await asyncio.sleep(0.3)
    return False


async def _wait_all_specialists() -> bool:
    specialist_names = ["triage", "root-cause", "remediation", "runbook"]
    tasks = [
        _wait_for(n, PORTS[n], "/.well-known/agent-card.json")
        for n in specialist_names
    ]
    results = await asyncio.gather(*tasks)
    for name, ok in zip(specialist_names, results):
        print(f"    :{PORTS[name]}  {name:<15}  {'OK (AgentCard served)' if ok else 'TIMEOUT'}")
    return all(results)


# ---------------------------------------------------------------------------
# Test queries
# ---------------------------------------------------------------------------

QUERIES = [
    ("1. Root cause lookup",
     "What was the root cause of the HikariCP connection pool exhaustion?"),
    ("2. Remediation lookup",
     "How do we fix Kafka consumer lag from a rebalance storm?"),
    ("3. Runbook lookup",
     "Give me the runbook for Redis cache stampede recovery"),
    ("4. Parallel fan-out — root cause + remediation",
     "Why did INC-1001 happen and how do we prevent it next time?"),
    ("5. Idempotency — same query as #1 again",
     "What was the root cause of the HikariCP connection pool exhaustion?"),
]


async def run_queries() -> None:
    async with httpx.AsyncClient() as client:
        for description, query in QUERIES:
            print(f"\n{'='*65}")
            print(f"  {description}")
            print(f"  Q: {query[:70]}")
            print(f"{'='*65}")
            t0 = time.perf_counter()
            try:
                r = await client.post(
                    f"http://127.0.0.1:{PORTS['orchestrator']}/query",
                    json={"query": query},
                    timeout=60.0,
                )
                r.raise_for_status()
                resp    = r.json()
                elapsed = round((time.perf_counter() - t0) * 1000)

                print(f"  corr_id      : {resp['correlation_id'][:20]}...")
                print(f"  triage       : {resp['triage_result']}")
                print(f"  specialist   : {resp['specialist_url']}")
                print(f"  total_ms     : {elapsed}ms (server: {resp['total_ms']}ms)")

                result = resp.get("result", "")
                safe   = result.encode("ascii", "replace").decode("ascii") if result else ""
                print(f"  result       : {safe[:200]}")

                for skill, pres in resp.get("parallel_results", {}).items():
                    safe_p = str(pres).encode("ascii", "replace").decode("ascii")
                    print(f"  [{skill}]  : {safe_p[:160]}")

                if resp.get("errors"):
                    print(f"  errors       : {resp['errors']}")

            except Exception as exc:
                print(f"  REQUEST FAILED: {exc}")

            await asyncio.sleep(0.3)


async def resilience_demo(procs: dict) -> None:
    print(f"\n{'='*65}")
    print("  RESILIENCE — kill remediation-agent, re-send fan-out query")
    print(f"{'='*65}")
    p = procs.get("remediation")
    if p and p.is_alive():
        p.terminate()
        await asyncio.sleep(0.5)
        print("  [demo] remediation-agent TERMINATED")

    async with httpx.AsyncClient() as client:
        t0 = time.perf_counter()
        r  = await client.post(
            f"http://127.0.0.1:{PORTS['orchestrator']}/query",
            json={"query": "Why did INC-1001 happen and how do we fix it?"},
            timeout=40.0,
        )
        r.raise_for_status()
        resp    = r.json()
        elapsed = round((time.perf_counter() - t0) * 1000)
        result  = (resp.get("result") or "").encode("ascii","replace").decode("ascii")
        print(f"  total_ms : {elapsed}ms")
        print(f"  result   : {result[:200]}")
        print(f"  errors   : {resp.get('errors', [])}")
        print("  Root-cause result still returned; remediation shows error.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 65)
    print("  REAL A2A MULTI-AGENT SYSTEM")
    print("  5 processes, 5 ports, A2A protocol (AgentCard + SendMessage)")
    print("=" * 65)

    procs = {
        "triage":      multiprocessing.Process(target=_run_triage,      daemon=True),
        "root-cause":  multiprocessing.Process(target=_run_rootcause,   daemon=True),
        "remediation": multiprocessing.Process(target=_run_remediation, daemon=True),
        "runbook":     multiprocessing.Process(target=_run_runbook,     daemon=True),
    }
    for p in procs.values():
        p.start()

    print("\n  Waiting for specialists (checking /.well-known/agent-card.json)...")
    if not asyncio.run(_wait_all_specialists()):
        print("  TIMEOUT: not all specialists started")
        sys.exit(1)

    print("  All specialist AgentCards served. Starting orchestrator...")
    orch_proc = multiprocessing.Process(target=_run_orchestrator, daemon=True)
    orch_proc.start()
    procs["orchestrator"] = orch_proc

    if not asyncio.run(_wait_for("orchestrator", PORTS["orchestrator"], "/health")):
        print("  TIMEOUT: orchestrator did not start")
        sys.exit(1)

    time.sleep(1.0)   # give orchestrator a moment to finish agent discovery

    print("\n  Skill routing discovered by orchestrator:")
    try:
        import httpx as _hx
        r = _hx.get(f"http://127.0.0.1:{PORTS['orchestrator']}/agents", timeout=3.0)
        for skill, url in r.json().get("skill_routing", {}).items():
            print(f"    {skill:<18} -> {url}")
    except Exception as e:
        print(f"    Could not fetch routing: {e}")

    asyncio.run(run_queries())
    asyncio.run(resilience_demo(procs))

    print(f"\n{'='*65}")
    print("  Demo complete. Terminating.")
    print(f"{'='*65}")
    for p in procs.values():
        if p.is_alive():
            p.terminate()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
