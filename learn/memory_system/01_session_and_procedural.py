"""
Memory System 01 — Short-Term Session & Procedural Memory (Redis)
=================================================================
Demonstrates fast working memory backed by Redis (with automatic
InMemoryRedis fallback in --mock / offline mode):
  1. SessionMemory     — active conversation history + task context (TTL 24h)
  2. ProceduralMemory  — agent skill registry & runbook cache (TTL 1h)

Run: uv run python -m learn.memory_system.01_session_and_procedural --mock
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import redis

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learn._common import InMemoryRedis, is_mock_mode, print_primm_header

REDIS_HOST = os.getenv("REDIS_API_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_API_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_API_KEY")


def get_redis_client(
    host: str = REDIS_HOST,
    port: int = REDIS_PORT,
    password: str | None = REDIS_PASSWORD,
    decode_responses: bool = True,
    mock: bool | None = None,
) -> Any:
    """Return a live Redis client if reachable, else an InMemoryRedis stand-in."""
    if is_mock_mode(mock):
        return InMemoryRedis()
    client = redis.Redis(
        host=host,
        port=port,
        password=password,
        decode_responses=decode_responses,
        health_check_interval=30,
        socket_connect_timeout=1,
    )
    try:
        client.ping()
        return client
    except Exception:
        return InMemoryRedis()


@dataclass
class SessionState:
    """State of an ongoing incident investigation thread."""

    thread_id: str
    user_id: str
    created_at: datetime
    last_activity: datetime
    messages: list[dict[str, str]]
    current_task: str | None = None
    task_history: list[str] | None = None
    context_window: list[dict[str, str]] | None = None

    def __post_init__(self) -> None:
        if self.task_history is None:
            self.task_history = []
        if self.context_window is None:
            self.context_window = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "messages": self.messages,
            "current_task": self.current_task,
            "task_history": self.task_history,
            "context_window": self.context_window,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        return cls(
            thread_id=data["thread_id"],
            user_id=data["user_id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_activity=datetime.fromisoformat(data["last_activity"]),
            messages=data["messages"],
            current_task=data.get("current_task"),
            task_history=data.get("task_history", []),
            context_window=data.get("context_window", []),
        )


class SessionMemory:
    """Short-term thread state stored under `session:{thread_id}` with TTL."""

    def __init__(self, redis_client: Any, ttl_seconds: int = 86400) -> None:
        self._redis = redis_client
        self._ttl = ttl_seconds

    @staticmethod
    def _key(thread_id: str) -> str:
        return f"session:{thread_id}"

    def create_session(self, thread_id: str | None = None, user_id: str = "anonymous") -> SessionState:
        thread_id = thread_id or str(uuid.uuid4())
        now = datetime.now()
        state = SessionState(
            thread_id=thread_id,
            user_id=user_id,
            created_at=now,
            last_activity=now,
            messages=[],
        )
        self._save(state)
        return state

    def get_session(self, thread_id: str) -> SessionState | None:
        data = self._redis.get(self._key(thread_id))
        return SessionState.from_dict(json.loads(data)) if data else None

    def update_session(
        self,
        thread_id: str,
        messages: list[dict[str, str]] | None = None,
        current_task: str | None = None,
        context_window: list[dict[str, Any]] | None = None,
    ) -> SessionState:
        state = self.get_session(thread_id)
        if not state:
            raise ValueError(f"Session {thread_id} not found")
        if messages:
            state.messages.extend(messages)
        if current_task:
            state.task_history.append(current_task)
            state.current_task = current_task
        if context_window:
            state.context_window = context_window
        state.last_activity = datetime.now()
        self._save(state)
        return state

    def _save(self, state: SessionState) -> None:
        self._redis.setex(self._key(state.thread_id), self._ttl, json.dumps(state.to_dict()))

    def delete_session(self, thread_id: str) -> bool:
        return bool(self._redis.delete(self._key(thread_id)))


class ProceduralMemory:
    """Cached agent skills and executable runbooks stored in Redis."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    @staticmethod
    def _agent_key(agent_name: str) -> str:
        return f"procedural:agent:{agent_name}"

    @staticmethod
    def _runbook_key(runbook_id: str) -> str:
        return f"procedural:runbook:{runbook_id}"

    def register_agent_skill(
        self,
        agent_name: str,
        skill_name: str,
        description: str,
        parameters: list[dict[str, Any]],
    ) -> bool:
        skill = {
            "skill_name": skill_name,
            "description": description,
            "parameters": parameters,
            "registered_at": datetime.now().isoformat(),
        }
        return bool(self._redis.hset(self._agent_key(agent_name), skill_name, json.dumps(skill)))

    def get_agent_skills(self, agent_name: str) -> list[dict[str, Any]]:
        skills = self._redis.hgetall(self._agent_key(agent_name))
        return [json.loads(v) for v in skills.values()] if skills else []

    def save_runbook(self, runbook_id: str, runbook: dict[str, Any]) -> bool:
        payload = dict(runbook)
        payload["updated_at"] = datetime.now().isoformat()
        return bool(self._redis.setex(self._runbook_key(runbook_id), 3600, json.dumps(payload)))

    def get_runbook(self, runbook_id: str) -> dict[str, Any] | None:
        data = self._redis.get(self._runbook_key(runbook_id))
        return json.loads(data) if data else None

    def search_runbooks(self, keywords: list[str]) -> list[dict[str, Any]]:
        runbooks = []
        cursor = "0"
        query_blob = " ".join(keywords).lower()
        while True:
            cursor, keys = self._redis.scan(cursor, match="procedural:runbook:*", count=100)
            for key in keys:
                data = self._redis.get(key)
                if not data:
                    continue
                rb = json.loads(data)
                rb_keywords = rb.get("keywords", []) + [rb.get("title", "")]
                if any(kw.lower() in query_blob or any(k.lower() in str(rb).lower() for k in keywords) for kw in rb_keywords):
                    runbooks.append(rb)
            if str(cursor) == "0":
                break
        return runbooks


def run_demo() -> None:
    client = get_redis_client()
    session_mem = SessionMemory(client)
    state = session_mem.create_session("demo-thread-1", user_id="engineer-1")
    session_mem.update_session(
        state.thread_id,
        messages=[{"role": "user", "content": "What happened in INC-1001?"}],
        current_task="investigate_incident",
    )
    loaded = session_mem.get_session("demo-thread-1")
    assert loaded is not None
    print(f"SessionMemory: thread={loaded.thread_id}, task={loaded.current_task}, msgs={len(loaded.messages)}")

    proc_mem = ProceduralMemory(client)
    proc_mem.register_agent_skill("triage", "classify", "Classify incident intent", [{"name": "query", "type": "str"}])
    proc_mem.save_runbook("RB-2001", {"title": "HikariCP Exhaustion Recovery", "keywords": ["hikaricp", "pool"], "steps": ["pg_terminate_backend", "rollback"]})
    found = proc_mem.search_runbooks(["hikaricp"])
    print(f"ProceduralMemory: skills={len(proc_mem.get_agent_skills('triage'))}, matched_runbooks={[r['title'] for r in found]}")


if __name__ == "__main__":
    print_primm_header(
        title="Memory System 01 — Session & Procedural Memory",
        subgoals=[
            "Persist conversation state & task history per thread_id with TTL",
            "Cache agent skills and operational runbooks in ProceduralMemory",
            "Seamlessly fall back to InMemoryRedis when Redis isn't running",
        ],
        predict_questions=[
            "Why do session keys include a TTL (e.g. 24h) in Redis?",
            "Why store procedural runbooks with short TTLs instead of hardcoding them in prompts?",
        ],
    )
    run_demo()
