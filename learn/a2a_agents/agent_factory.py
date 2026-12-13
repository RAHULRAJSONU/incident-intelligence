"""
Factory that wires an AgentExecutor into a real A2A-compliant FastAPI server.

THE A2A SERVER CONTRACT
  Every A2A server must expose:
    GET  /.well-known/agent-card.json   <- agent discovery
    POST /                              <- REST task submission  (spec §4.3)
    POST /stream                        <- SSE streaming         (spec §4.4)

  The SDK's add_a2a_routes_to_fastapi() adds all these automatically once
  you give it a RequestHandler backed by your AgentExecutor.

WHAT AgentExecutor DOES
  You subclass AgentExecutor and implement execute(context, event_queue).
  - context.message  contains the incoming A2A Message (with Parts).
  - event_queue      is where you enqueue TaskStatus / Artifact events.
  The SDK reads those events and streams them back to the caller.
"""
from __future__ import annotations

from typing import Any

import uvicorn
from fastapi import FastAPI

from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.events.in_memory_queue_manager import InMemoryQueueManager
from a2a.server.request_handlers.default_request_handler_v2 import DefaultRequestHandlerV2
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.fastapi_routes import add_a2a_routes_to_fastapi
from a2a.server.routes.rest_routes import create_rest_routes
from a2a.server.tasks.inmemory_task_store import InMemoryTaskStore
from a2a.types import AgentCard


def build_a2a_app(card: AgentCard, executor: AgentExecutor) -> FastAPI:
    """
    Wire an AgentExecutor into a fully A2A-compliant FastAPI application.

    The resulting app exposes:
      GET  /.well-known/agent-card.json
      POST /                            (REST task)
      POST /stream                      (SSE streaming)
    """
    app          = FastAPI(title=card.name)
    task_store   = InMemoryTaskStore()
    queue_mgr    = InMemoryQueueManager()

    handler = DefaultRequestHandlerV2(
        agent_executor = executor,
        task_store     = task_store,
        agent_card     = card,
        queue_manager  = queue_mgr,
    )

    agent_card_routes = create_agent_card_routes(agent_card=card)
    rest_routes       = create_rest_routes(request_handler=handler)

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes = agent_card_routes,
        rest_routes       = rest_routes,
    )

    return app


def run_agent(card: AgentCard, executor: AgentExecutor, port: int) -> None:
    app = build_a2a_app(card, executor)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
