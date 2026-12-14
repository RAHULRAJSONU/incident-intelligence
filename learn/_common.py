"""
Shared utilities for the learn/ curriculum.

Provides:
- Reliable repo-root and dataset loaders (documents.json, evaluation_queries.json)
- Deterministic MockChatModel + get_chat_model(mock=...) compatible with LCEL `|`,
  .with_structured_output(), and .bind_tools()
- Offline litellm_completion() wrapper
- Deterministic offline embedding helper & InMemoryRedis stand-in
- PRIMM + Subgoal Labeling display helpers
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import uuid
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda


def get_repo_root() -> Path:
    """Return the workspace root (parent of learn/)."""
    return Path(__file__).resolve().parent.parent


def get_raw_data_dir() -> Path:
    """Return src/incident_intelligence/data/raw/."""
    return get_repo_root() / "src" / "incident_intelligence" / "data" / "raw"


def load_raw_documents() -> list[dict[str, Any]]:
    """Load the 24 incident intelligence raw documents."""
    path = get_raw_data_dir() / "documents.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_evaluation_queries() -> list[dict[str, Any]]:
    """Load the benchmark evaluation queries and ground-truth IDs."""
    path = get_raw_data_dir() / "evaluation_queries.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def is_mock_mode(mock: bool | None = None) -> bool:
    """True when --mock is passed, LEARN_MOCK=1, or GROQ_API_KEY is absent/placeholder."""
    if mock is not None:
        return mock
    if "--mock" in sys.argv or os.getenv("LEARN_MOCK", os.getenv("LEARN_MOCK_MODE", "")).strip() in ("1", "true", "yes"):
        return True
    key = os.getenv("GROQ_API_KEY", "").strip()
    return key in ("", "placeholder", "your_groq_api_key_here")


def _extract_incident_id(text: str) -> str:
    match = re.search(r"\b(INC-\d{4}|RB-\d{4}|ADR-\d{4}|PRD-\d{4})\b", text.upper())
    return match.group(1) if match else "INC-1001"


def _flatten_prompt_input(prompt_input: Any) -> str:
    if hasattr(prompt_input, "to_messages"):
        prompt_input = prompt_input.to_messages()
    if isinstance(prompt_input, str):
        return prompt_input
    if isinstance(prompt_input, list):
        parts = []
        for m in prompt_input:
            role = getattr(m, "type", m.get("role", "") if isinstance(m, dict) else "")
            content = getattr(m, "content", m.get("content", str(m)) if isinstance(m, dict) else str(m))
            parts.append(f"[{role}] {content}" if role else str(content))
        return "\n".join(parts)
    return str(prompt_input)


def _mock_pydantic_value(schema: type[Any], text: str) -> Any:
    """Populate a Pydantic BaseModel deterministically from prompt text."""
    lower = text.lower()
    inc_id = _extract_incident_id(text)
    schema_name = getattr(schema, "__name__", "")

    if schema_name == "IncidentSummary":
        return schema(
            incident_id=inc_id,
            root_cause="Unindexed JPA query on customer_sessions (18.4M rows) exhausted HikariCP pool.",
            severity="SEV-1" if "sev-1" in lower else "SEV-2",
            duration_minutes=46 if "46" in lower else 15,
            services_affected=["customer-api", "edge-gateway"],
            corrective_actions=[
                "Added composite index on customer_sessions(tenant_uuid, session_state).",
                "Decoupled readiness probes from PostgreSQL health checks (ADR-3002).",
            ],
            lessons_learned="Unbounded retries convert slow DB queries into retry amplification.",
        )

    if schema_name == "ClassifiedIncident":
        return schema(
            incident_id=inc_id,
            category="database" if "hikaricp" in lower or "jpa" in lower else "configuration",
            confidence=0.92,
            reasoning="Query and connection-pool saturation point directly to database indexing.",
        )

    # Generic schema builder for custom BaseModels in demos
    values: dict[str, Any] = {}
    for name, field_info in schema.model_fields.items():
        ann = field_info.annotation
        if isinstance(ann, type) and issubclass(ann, Enum):
            values[name] = list(ann)[0]
        elif ann in (int, "int"):
            values[name] = 1
        elif ann in (float, "float"):
            values[name] = 0.9
        elif ann in (bool, "bool"):
            values[name] = True
        elif "list" in str(ann).lower():
            values[name] = ["item-1"]
        elif name == "incident_id":
            values[name] = inc_id
        elif name == "severity":
            values[name] = "SEV-1" if "sev-1" in lower else "SEV-2"
        else:
            values[name] = f"{inc_id} verified summary"
    return schema(**values)


class _MockToolBoundModel(Runnable[Any, AIMessage]):
    """Deterministic Mock wrapper supporting LangGraph ToolNode loops."""

    def __init__(self, tools: Sequence[Any]) -> None:
        self._tool_names = [getattr(t, "name", str(t)) for t in tools]

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        messages = input.to_messages() if hasattr(input, "to_messages") else input
        if not isinstance(messages, list):
            messages = [messages]

        # Only inspect messages from the latest human turn onward so multi-turn
        # checkpointer history doesn't trick MockToolBoundModel into skipping tools.
        last_human_idx = 0
        for idx, m in enumerate(messages):
            if getattr(m, "type", "") in ("human", "user"):
                last_human_idx = idx
        current_turn = messages[last_human_idx:]

        has_tool_output = any(isinstance(m, ToolMessage) for m in current_turn)
        if has_tool_output:
            tool_notes = [
                getattr(m, "content", str(m))[:120]
                for m in current_turn
                if isinstance(m, ToolMessage)
            ]
            return AIMessage(
                content=(
                    "[MockAgent] Synthesised answer from tool observations: "
                    + " | ".join(tool_notes)
                )
            )

        user_text = " ".join(
            getattr(m, "content", str(m))
            for m in current_turn
            if getattr(m, "type", "") in ("human", "user")
        ).lower()

        tool_calls: list[dict[str, Any]] = []
        if "summarise_lessons_learned" in self._tool_names and "lesson" in user_text:
            tool_calls.append(
                {
                    "name": "summarise_lessons_learned",
                    "args": {},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            )
        if "search_incidents" in self._tool_names and (
            "hikaricp" in user_text or "database" in user_text or "redis" in user_text or "kafka" in user_text
        ):
            kw = "database" if "database" in user_text else ("redis" if "redis" in user_text else ("hikaricp" if "hikaricp" in user_text else "kafka"))
            tool_calls.append(
                {
                    "name": "search_incidents",
                    "args": {"query": kw},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            )
        if "get_incident_detail" in self._tool_names and "inc-1001" in user_text:
            tool_calls.append(
                {
                    "name": "get_incident_detail",
                    "args": {"incident_id": "INC-1001"},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            )
        if "get_severity_stats" in self._tool_names and (
            "stat" in user_text or "count" in user_text or "how many" in user_text or "severity" in user_text
        ):
            tool_calls.append(
                {
                    "name": "get_severity_stats",
                    "args": {},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            )
        if "search_incidents_by_service" in self._tool_names:
            tool_calls.append(
                {
                    "name": "search_incidents_by_service",
                    "args": {"service": "customer-api"},
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            )
        if "draft_jira_ticket" in self._tool_names and ("jira" in user_text or "ticket" in user_text):
            tool_calls.append(
                {
                    "name": "draft_jira_ticket",
                    "args": {
                        "title": "Follow-up index hardening for INC-1001",
                        "description": "Verify composite index and retry jitter across services.",
                        "priority": "High",
                    },
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            )
        if not tool_calls and self._tool_names:
            first_tool = self._tool_names[0]
            default_args: dict[str, Any] = {}
            if "search" in first_tool:
                default_args = {"query": "INC-1001"}
            tool_calls.append(
                {
                    "name": first_tool,
                    "args": default_args,
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            )

        return AIMessage(content="", tool_calls=tool_calls)


class MockChatModel(Runnable[Any, AIMessage]):
    """
    Deterministic offline LLM stand-in compatible with LangChain LCEL (`prompt | llm`),
    `.with_structured_output(Schema)`, and `.bind_tools(TOOLS)`.
    """

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        text = _flatten_prompt_input(input)
        lower = text.lower()

        # 1. ReWOO planning JSON
        if "result_var" in lower and "tool_name" in lower:
            plan = [
                {
                    "tool_name": "search_incidents_by_service",
                    "arguments": {"service": "customer-api"},
                    "result_var": "incidents",
                },
                {
                    "tool_name": "get_sla_budget",
                    "arguments": {"severity": "SEV-1"},
                    "result_var": "sla",
                },
                {
                    "tool_name": "get_on_call_team",
                    "arguments": {"service": "customer-api"},
                    "result_var": "team",
                },
            ]
            return AIMessage(content=json.dumps(plan))

        # 2. Relevance grader JSON (LangGraph / CRAG)
        if '{"relevant":' in lower or '"relevant": true' in lower:
            q_part = lower.split("document:", 1)[0]
            d_part = lower.split("document:", 1)[1] if "document:" in lower else lower
            relevant = any(
                kw in d_part and kw in q_part
                for kw in ("hikaricp", "inc-1001", "kafka", "inc-1002", "redis", "customer_sessions")
            )
            return AIMessage(content=json.dumps({"relevant": relevant}))

        # 3. LLM-as-judge / reranker JSON (evals)
        if '"score":' in lower:
            if "capital of france" in lower or "unrelated" in lower:
                return AIMessage(content=json.dumps({"score": 0.1, "reason": "Context does not support out-of-domain claim."}))
            if "fix inc-" in lower or "hikaricp" in lower:
                return AIMessage(content=json.dumps({"score": 0.95, "reason": "Passage directly answers the incident query."}))
            return AIMessage(content=json.dumps({"score": 0.8, "reason": "Answer aligns with retrieved incident evidence."}))

        # 3b. Structured citation JSON (25_rag_evals_and_optimization)
        if '"citations":' in lower:
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": "INC-1001 was caused by an unindexed JPA query on customer_sessions exhausting HikariCP.",
                        "citations": ["INC-1001-rootcause", "INC-1001-summary"],
                    }
                )
            )

        # 4. Strict grounding / out-of-domain check
        context_part, question_part = self._split_context_question(lower)
        strict_mode = "not found in provided context" in lower

        if "capital of france" in lower or (
            question_part and "inc-1002" in question_part and context_part and "inc-1002" not in context_part
        ):
            if strict_mode:
                return AIMessage(content="Not found in provided context.")
            if "only on the provided context" in lower or "insufficient" in lower or "based only" in lower:
                return AIMessage(content="I don't have that information.")

        # 5. One-word classifier prompts (LCEL / multi-agent triage / tiering)
        if "nano, mid, or frontier" in lower:
            q_tail = lower.split("question:")[-1]
            if any(w in q_tail for w in ("why", "design", "runbook", "root cause", "sev-1")):
                return AIMessage(content="frontier")
            if any(w in q_tail for w in ("compare", "summarise", "summarize", "versus")):
                return AIMessage(content="mid")
            return AIMessage(content="nano")
        if "root_cause | remediation" in lower:
            triage_target = lower.split("[human]")[-1].split("query:")[-1]
            if "runbook" in triage_target:
                return AIMessage(content="runbook")
            if "stat" in triage_target or "how many" in triage_target:
                return AIMessage(content="statistics")
            if "why" in triage_target or "root cause" in triage_target or "caused" in triage_target:
                return AIMessage(content="root_cause")
            if "fix" in triage_target or "remediat" in triage_target or "prevent" in triage_target:
                return AIMessage(content="remediation")
            return AIMessage(content="root_cause")
        if "in one word" in lower:
            return AIMessage(content="database")

        # 6. Domain answers (prioritise the user query over background knowledge base)
        query_focus = lower
        if "query:" in lower:
            query_focus = lower.split("query:")[-1]
        elif "question:" in lower:
            query_focus = lower.split("question:")[-1]

        if "inc-1002" in query_focus or "kafka" in query_focus:
            return AIMessage(
                content=(
                    "INC-1002 resulted from a Kafka consumer rebalance storm after changing "
                    "partition counts without adjusting session timeouts. Mitigate with "
                    "session.timeout.ms=45000, max.poll.records=100, and idempotency keys."
                )
            )

        if "inc-1003" in query_focus or "redis" in query_focus:
            return AIMessage(
                content=(
                    "INC-1003 was a Redis cache stampede in auth-service triggered by synchronized "
                    "bulk TTL expiry. Mitigate with TTL jitter and probabilistic early expiration."
                )
            )

        if "inc-1001" in lower or "hikaricp" in lower:
            return AIMessage(
                content=(
                    "INC-1001 was caused by an unindexed JPA query on customer_sessions "
                    "(18.4M rows) in v4.18.2, exhausting the 30-connection HikariCP pool "
                    "and amplified 4.6x by unjittered Resilience4j retries. "
                    "Corrective actions: rolled back to v4.18.1, added composite index, "
                    "and decoupled readiness probes (ADR-3002)."
                )
            )

        if "inc-1002" in lower or "kafka" in lower:
            return AIMessage(
                content=(
                    "INC-1002 resulted from a Kafka consumer rebalance storm after changing "
                    "partition counts without adjusting session timeouts. Mitigate with "
                    "session.timeout.ms=45000, max.poll.records=100, and idempotency keys."
                )
            )

        if "inc-1003" in lower or "redis" in lower:
            return AIMessage(
                content=(
                    "INC-1003 was a Redis cache stampede in auth-service triggered by synchronized "
                    "bulk TTL expiry. Mitigate with TTL jitter and probabilistic early expiration."
                )
            )

        return AIMessage(content="[MockChatModel] Answer grounded in supplied context.")

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Runnable[Any, Any]:
        """Return a Runnable producing a deterministic Pydantic instance for schema."""
        return RunnableLambda(lambda x: _mock_pydantic_value(schema, _flatten_prompt_input(x)))

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, AIMessage]:
        """Return a Runnable simulating tool-calling AIMessage objects."""
        return _MockToolBoundModel(tools)

    @staticmethod
    def _split_context_question(lower_text: str) -> tuple[str, str]:
        if "context:" in lower_text and "question:" in lower_text:
            after_ctx = lower_text.split("context:", 1)[1]
            ctx, q = after_ctx.split("question:", 1)
            return ctx, q
        return "", lower_text


def get_chat_model(mock: bool | None = None) -> Any:
    """Return real ChatGroq if configured and not in mock mode, else MockChatModel."""
    if is_mock_mode(mock):
        return MockChatModel()
    from incident_intelligence.generation.chain import create_chat_model

    return create_chat_model()


def litellm_completion(
    model: str,
    messages: list[dict[str, Any]],
    mock: bool | None = None,
    **kwargs: Any,
) -> Any:
    """
    Wrapper around litellm.completion() that returns a deterministic LiteLLM-compatible
    response object in offline/--mock mode.
    """
    if not is_mock_mode(mock):
        import litellm

        return litellm.completion(model=model, messages=messages, **kwargs)

    prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
    reply = MockChatModel().invoke(prompt_text).content
    prompt_tokens = max(8, len(prompt_text.split()))
    max_tokens = kwargs.get("max_tokens")
    words = reply.split()
    if isinstance(max_tokens, int) and max_tokens > 0:
        words = words[: max(4, max_tokens // 2)]
        reply = " ".join(words)
    completion_tokens = max(4, len(words))

    return SimpleNamespace(
        model=f"mock/{model}",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(role="assistant", content=reply),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def deterministic_embed_texts(texts: list[str], dim: int = 384) -> np.ndarray:
    """
    Deterministic normalized bag-of-character-trigram/word hash embeddings (dim=384).
    Lets vector/cosine demos run cleanly offline without downloading HuggingFace models.
    """
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = re.findall(r"[a-z0-9_-]+", text.lower())
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            matrix[row, h % dim] += 1.0
            for i in range(max(0, len(tok) - 2)):
                tri = tok[i : i + 3]
                th = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16)
                matrix[row, th % dim] += 0.5
        norm = np.linalg.norm(matrix[row])
        if norm > 0:
            matrix[row] /= norm
    return matrix


class InMemoryRedis:
    """Minimal offline Redis stand-in supporting string, list, hash, sorted-set, stream, scan, and TTL ops."""

    def __init__(self) -> None:
        self._kv: dict[str, str] = {}
        self._expires: dict[str, float] = {}
        self._lists: dict[str, list[str]] = {}
        self._hashes: dict[str, dict[str, str]] = {}
        self._zsets: dict[str, dict[str, float]] = {}
        self._streams: dict[str, list[tuple[str, dict[str, str]]]] = {}

    def _prune(self, key: str) -> None:
        exp = self._expires.get(key)
        if exp is not None and time.time() > exp:
            self._kv.pop(key, None)
            self._lists.pop(key, None)
            self._hashes.pop(key, None)
            self._zsets.pop(key, None)
            self._streams.pop(key, None)
            self._expires.pop(key, None)

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> str | None:
        self._prune(key)
        return self._kv.get(key)

    def set(self, key: str, value: Any, ex: int | None = None) -> bool:
        self._kv[key] = str(value)
        if ex is not None:
            self._expires[key] = time.time() + ex
        return True

    def setex(self, key: str, seconds: int, value: Any) -> bool:
        return self.set(key, value, ex=seconds)

    def delete(self, *keys: str) -> int:
        deleted = 0
        for key in keys:
            if key in self._kv or key in self._lists or key in self._hashes or key in self._zsets or key in self._streams:
                deleted += 1
            self._kv.pop(key, None)
            self._lists.pop(key, None)
            self._hashes.pop(key, None)
            self._zsets.pop(key, None)
            self._streams.pop(key, None)
            self._expires.pop(key, None)
        return deleted

    def incr(self, key: str) -> int:
        self._prune(key)
        val = int(self._kv.get(key, "0")) + 1
        self._kv[key] = str(val)
        return val

    def expire(self, key: str, seconds: int) -> bool:
        self._expires[key] = time.time() + seconds
        return True

    def lpush(self, key: str, *values: Any) -> int:
        lst = self._lists.setdefault(key, [])
        for v in values:
            lst.insert(0, str(v))
        return len(lst)

    def ltrim(self, key: str, start: int, end: int) -> bool:
        lst = self._lists.get(key, [])
        stop = None if end == -1 else end + 1
        self._lists[key] = lst[start:stop]
        return True

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        lst = self._lists.get(key, [])
        stop = None if end == -1 else end + 1
        return list(lst[start:stop])

    def zadd(self, key: str, mapping: dict[str, float]) -> int:
        zset = self._zsets.setdefault(key, {})
        added = 0
        for member, score in mapping.items():
            if member not in zset:
                added += 1
            zset[str(member)] = float(score)
        return added

    def zrange(self, key: str, start: int, end: int, withscores: bool = False) -> list[Any]:
        zset = self._zsets.get(key, {})
        ordered = sorted(zset.items(), key=lambda x: x[1])
        stop = None if end == -1 else end + 1
        sliced = ordered[start:stop]
        return sliced if withscores else [m for m, _ in sliced]

    def zrevrange(self, key: str, start: int, end: int, withscores: bool = False) -> list[Any]:
        zset = self._zsets.get(key, {})
        ordered = sorted(zset.items(), key=lambda x: x[1], reverse=True)
        stop = None if end == -1 else end + 1
        sliced = ordered[start:stop]
        return sliced if withscores else [m for m, _ in sliced]

    def hset(self, key: str, field: Any, value: Any) -> int:
        h = self._hashes.setdefault(key, {})
        f = str(field)
        is_new = 0 if f in h else 1
        h[f] = str(value)
        return is_new

    def hgetall(self, key: str) -> dict[str, str]:
        self._prune(key)
        return dict(self._hashes.get(key, {}))

    def xadd(self, key: str, fields: dict[str, Any]) -> str:
        stream = self._streams.setdefault(key, [])
        entry_id = f"{int(time.time() * 1000)}-{len(stream)}"
        stream.append((entry_id, {str(k): str(v) for k, v in fields.items()}))
        return entry_id

    def xrange(self, key: str, count: int = 100) -> list[tuple[str, dict[str, str]]]:
        return list(self._streams.get(key, [])[:count])

    def scan(self, cursor: Any = "0", match: str = "*", count: int = 100) -> tuple[str, list[str]]:
        return "0", self.keys(match)[:count]

    def keys(self, pattern: str = "*") -> list[str]:
        prefix = pattern.rstrip("*")
        all_keys = set(self._kv) | set(self._lists) | set(self._hashes) | set(self._zsets) | set(self._streams)
        return sorted(k for k in all_keys if k.startswith(prefix))


def print_primm_header(
    title: str,
    subgoals: list[str],
    predict_questions: list[str],
) -> None:
    """Display a compact Subgoal Map and Predict prompts before running code."""
    print("=" * 70)
    print(title)
    print("=" * 70)
    print("\nSubgoals (functional stages):")
    for idx, sg in enumerate(subgoals, 1):
        print(f"  {idx}. {sg}")
    print("\nPRIMM — Predict BEFORE inspecting output:")
    for idx, q in enumerate(predict_questions, 1):
        print(f"  [?] {idx}. {q}")
    print()


def load_sibling_module(anchor_file: str, mod_name: str, filename: str) -> Any:
    """Load a numeric-prefixed sibling module while registering it in sys.modules."""
    import importlib.util

    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, Path(anchor_file).with_name(filename))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod
