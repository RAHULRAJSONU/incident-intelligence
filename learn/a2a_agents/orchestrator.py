"""
Orchestrator — port 9100

Uses the official a2a.client SDK to communicate with every specialist.

A2A CLIENT FLOW (what happens on every call)
  1. create_client(agent_url)
       → fetches /.well-known/agent-card.json
       → parses capabilities, skills, endpoint
  2. client.send_message(SendMessageRequest)
       → POST to the agent's REST endpoint
       → returns AsyncIterator[StreamResponse]
  3. iterate StreamResponse events
       → TaskStatusUpdateEvent  WORKING     (agent acknowledged)
       → TaskStatusUpdateEvent  COMPLETED   (result in status.message)

This is the exact wire protocol defined in the A2A spec §4.3.
The orchestrator never imports specialist agent modules — it only knows URLs.
That is the entire point of A2A: agents are opaque services.
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from a2a.client import create_client, ClientConfig
from a2a.types import (
    Message, Part, Role, SendMessageRequest, TaskState,
)

from .shared import PORTS, base_url
from .triage_agent import _text_message


# ---------------------------------------------------------------------------
# A2A helper — send one message to one agent and collect the final result
# ---------------------------------------------------------------------------
async def call_a2a_agent(agent_base_url: str, query: str) -> str:
    """
    Discover agent via its AgentCard, send a message, return the result text.
    Uses the official a2a-sdk create_client + ClientConfig with shared httpx.
    """
    async with httpx.AsyncClient() as http:
        # Step 1: resolve AgentCard and build Client — all via the official SDK
        try:
            config = ClientConfig(httpx_client=http, streaming=True,
                              supported_protocol_bindings=["HTTP+JSON"])
            client = await create_client(agent_base_url, client_config=config)
        except Exception as exc:
            return f"[client setup failed: {exc}]"

        request = SendMessageRequest(
            message = Message(
                message_id = str(uuid.uuid4()),
                role       = Role.ROLE_USER,
                parts      = [Part(text=query)],
            )
        )

        result_text = ""
        try:
            async for event in client.send_message(request):
                if event.HasField("status_update"):
                    su    = event.status_update
                    state = su.status.state
                    if state == TaskState.TASK_STATE_COMPLETED:
                        msg = su.status.message
                        if msg and msg.parts:
                            for part in msg.parts:
                                if part.HasField("text"):
                                    result_text += part.text
                        break
                    elif state == TaskState.TASK_STATE_FAILED:
                        result_text = "[agent failed]"
                        break

                elif event.HasField("message"):
                    for part in event.message.parts:
                        if part.HasField("text"):
                            result_text += part.text

                elif event.HasField("task"):
                    t = event.task
                    if t.status.state == TaskState.TASK_STATE_COMPLETED:
                        msg = t.status.message
                        if msg and msg.parts:
                            for part in msg.parts:
                                if part.HasField("text"):
                                    result_text += part.text
                        break

        except Exception as exc:
            result_text = f"[call error: {exc}]"

    return result_text or "[no result]"


# ---------------------------------------------------------------------------
# Orchestrator FastAPI app
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query:           str
    user_id:         str = "anonymous"
    force_task_type: str = ""


class QueryResponse(BaseModel):
    query:            str
    triage_result:    str
    specialist_url:   str
    result:           str
    parallel_results: dict[str, str] = {}
    correlation_id:   str
    total_ms:         float
    errors:           list[str] = []


# Skill → agent URL mapping (populated at startup via AgentCard discovery)
_SKILL_TO_URL: dict[str, str] = {}


async def _discover_agents() -> None:
    """
    Discover all specialists by fetching their AgentCards.
    Populates _SKILL_TO_URL so the orchestrator can route by skill name.
    """
    agent_names = ["triage", "root-cause", "remediation", "runbook"]
    async with httpx.AsyncClient() as http:
        for name in agent_names:
            url = base_url(name)
            card_url = f"{url}/.well-known/agent-card.json"
            try:
                r = await http.get(card_url, timeout=3.0)
                r.raise_for_status()
                card_data = r.json()
                for skill in card_data.get("skills", []):
                    _SKILL_TO_URL[skill["id"]] = url
                print(f"  [orchestrator] discovered {name} "
                      f"skills={[s['id'] for s in card_data.get('skills',[])]}")
            except Exception as exc:
                print(f"  [orchestrator] MISS {name}: {exc}")


def _extra_skills(primary: str, query: str) -> list[str]:
    """Fan-out: extra skills to call in parallel alongside the primary."""
    q      = query.lower()
    extras = []
    if primary == "root_cause" and any(
        w in q for w in ["fix", "prevent", "resolve", "how to"]
    ):
        extras.append("remediation")
    if "runbook" in q and primary != "runbook":
        extras.append("runbook")
    return [s for s in dict.fromkeys(extras) if s != primary and s in _SKILL_TO_URL]


def build_orchestrator() -> FastAPI:
    import time
    app = FastAPI(title="A2A Orchestrator")

    @app.on_event("startup")
    async def startup():
        await _discover_agents()

    @app.get("/health")
    async def health():
        return {"status": "alive", "agent": "orchestrator",
                "known_skills": list(_SKILL_TO_URL.keys())}

    @app.get("/agents")
    async def list_agents():
        return {"skill_routing": _SKILL_TO_URL}

    @app.post("/query", response_model=QueryResponse)
    async def handle_query(req: QueryRequest):
        t0             = time.perf_counter()
        correlation_id = str(uuid.uuid4())
        errors: list[str] = []

        # ---- Step 1: Triage ------------------------------------------------
        if req.force_task_type:
            task_type = req.force_task_type
        else:
            triage_url = _SKILL_TO_URL.get("triage")
            if not triage_url:
                return QueryResponse(
                    query=req.query, triage_result="unknown", specialist_url="",
                    result="Triage agent not discovered",
                    correlation_id=correlation_id, total_ms=0.0,
                    errors=["triage not discovered"],
                )
            triage_result = await call_a2a_agent(triage_url, req.query)
            task_type = triage_result.strip().lower().split()[0]
            valid = {"root_cause", "remediation", "runbook", "statistics"}
            if task_type not in valid:
                task_type = "root_cause"

        print(f"  [orchestrator] corr={correlation_id[:8]} "
              f"query='{req.query[:50]}' -> task_type={task_type}")

        # ---- Step 2: Specialist call ---------------------------------------
        specialist_url = _SKILL_TO_URL.get(task_type)
        if not specialist_url:
            return QueryResponse(
                query=req.query, triage_result=task_type, specialist_url="",
                result=f"No agent discovered for skill '{task_type}'",
                correlation_id=correlation_id, total_ms=0.0,
                errors=[f"no agent for {task_type}"],
            )

        # ---- Step 3: Parallel fan-out --------------------------------------
        extra     = _extra_skills(task_type, req.query)
        all_calls = [(task_type, specialist_url)] + [
            (s, _SKILL_TO_URL[s]) for s in extra
        ]

        if len(all_calls) > 1:
            print(f"  [orchestrator] corr={correlation_id[:8]} "
                  f"parallel fan-out: {[s for s,_ in all_calls]}")

        results = await asyncio.gather(
            *[call_a2a_agent(url, req.query) for _, url in all_calls],
            return_exceptions=True,
        )

        primary_result    = ""
        parallel_results: dict[str, str] = {}
        for (skill, _), res in zip(all_calls, results):
            if isinstance(res, Exception):
                errors.append(f"{skill}: {res}")
                val = f"[error: {res}]"
            else:
                val = str(res)
            if skill == task_type:
                primary_result = val
            else:
                parallel_results[skill] = val

        total_ms = round((time.perf_counter() - t0) * 1000, 1)
        print(f"  [orchestrator] corr={correlation_id[:8]} "
              f"done in {total_ms}ms")

        return QueryResponse(
            query            = req.query,
            triage_result    = task_type,
            specialist_url   = specialist_url,
            result           = primary_result,
            parallel_results = parallel_results,
            correlation_id   = correlation_id,
            total_ms         = total_ms,
            errors           = errors,
        )

    return app


if __name__ == "__main__":
    print(f"[orchestrator] A2A orchestrator on port {PORTS['orchestrator']}")
    uvicorn.run(
        build_orchestrator(),
        host="127.0.0.1",
        port=PORTS["orchestrator"],
        log_level="warning",
    )
