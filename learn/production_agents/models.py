"""Wire models for learn/production_agents/ microservice demos."""
from __future__ import annotations

import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

PORTS: dict[str, int] = {
    "orchestrator": 9100,
    "triage": 9101,
    "root_cause": 9102,
    "remediation": 9103,
    "runbook": 9104,
}


def agent_url(name: str) -> str:
    return f"http://127.0.0.1:{PORTS[name]}"


class Skill(BaseModel):
    name: str
    description: str


class AgentCard(BaseModel):
    agent_id: str
    name: str
    description: str
    skills: list[Skill]
    endpoint: str


class TaskStatus(str, Enum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


class TaskRequest(BaseModel):
    task_id: str = Field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    correlation_id: str = ""
    idempotency_key: str = ""
    task_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    attempt: int = 1


class TaskResponse(BaseModel):
    task_id: str
    correlation_id: str
    status: TaskStatus
    result: Any = None
    error: str = ""
    agent_id: str = ""
    duration_ms: float = 0.0
