"""
Reference solutions for learn/exercises/ex01..ex04.

Only consult AFTER attempting the TODOs and running `--check`!
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Sequence, TypeVar

import numpy as np

from incident_intelligence.intent.router import default_router
from learn.exercises.ex02_resiliency_and_budgets import CircuitOpenError, CircuitState

T = TypeVar("T")


# --- EX01 Solutions ---

def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def mmr_select(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    doc_ids: Sequence[str],
    lambda_param: float = 0.7,
    top_k: int = 2,
) -> list[tuple[str, float]]:
    if top_k <= 0 or len(doc_ids) == 0:
        return []
    q_norm = query_vec / np.linalg.norm(query_vec)
    d_norms = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)

    selected: list[int] = []
    selected_scores: list[float] = []
    remaining = list(range(len(doc_ids)))

    for _ in range(min(top_k, len(doc_ids))):
        relevance = d_norms[remaining] @ q_norm
        if selected:
            max_sim = (d_norms[remaining] @ d_norms[selected].T).max(axis=1)
        else:
            max_sim = np.zeros(len(remaining))
        mmr_scores = lambda_param * relevance - (1 - lambda_param) * max_sim
        best_pos = int(np.argmax(mmr_scores))
        best_idx = remaining[best_pos]
        selected.append(best_idx)
        selected_scores.append(float(mmr_scores[best_pos]))
        remaining.remove(best_idx)

    return [(doc_ids[i], score) for i, score in zip(selected, selected_scores)]


def should_abstain(
    max_dense_score: float,
    max_bm25_score: float,
    min_dense: float = 0.25,
    min_bm25: float = 5.0,
) -> bool:
    return max_dense_score < min_dense and max_bm25_score < min_bm25


# --- EX02 Solutions ---

def compute_backoff(
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter_fraction: float = 0.25,
    rand_val: float = 0.5,
) -> float:
    raw = min(max_delay, base_delay * (2**attempt))
    return raw + raw * jitter_fraction * rand_val


class ReferenceCircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock or (lambda: 0.0)
        self.state = CircuitState.CLOSED
        self.failures = 0
        self.opened_at: float | None = None

    def call(self, fn: Callable[[], T]) -> T:
        if self.state == CircuitState.OPEN:
            elapsed = self._clock() - (self.opened_at or 0.0)
            if elapsed >= self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
            else:
                raise CircuitOpenError("Circuit breaker is OPEN")

        try:
            result = fn()
        except Exception:
            self.failures += 1
            if self.state == CircuitState.HALF_OPEN or self.failures >= self.failure_threshold:
                self.state = CircuitState.OPEN
                self.opened_at = self._clock()
            raise

        self.failures = 0
        self.state = CircuitState.CLOSED
        return result


def trim_messages_to_budget(
    messages: list[dict[str, str]],
    max_tokens: int,
    token_counter: Callable[[str], int] | None = None,
) -> list[dict[str, str]]:
    count_fn = token_counter or (lambda s: max(1, len(s) // 4))
    kept: list[dict[str, str]] = []
    used = 0
    for msg in reversed(messages):
        cost = count_fn(msg.get("content", "")) + 4
        if used + cost > max_tokens:
            break
        kept.append(msg)
        used += cost
    return list(reversed(kept))


# --- EX03 Solutions ---

def find_runbooks_for_incident(
    triples: list[tuple[str, str, str]],
    incident_id: str,
) -> list[str]:
    runbooks: set[str] = set()
    components: set[str] = set()

    for sub, pred, obj in triples:
        if sub == incident_id:
            if pred in ("mitigated_by", "mitigatedBy", "references") and obj.startswith("RB-"):
                runbooks.add(obj)
            if pred in ("caused_by", "causedBy"):
                components.add(obj)

    for sub, pred, obj in triples:
        if pred == "covers" and obj in components and sub.startswith("RB-"):
            runbooks.add(sub)

    return sorted(runbooks)


def select_retrieval_strategy(query: str) -> str:
    return default_router.route(query).retrieval_method


# --- EX04 Solutions ---

def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 3) -> float:
    if k <= 0 or not retrieved:
        return 0.0
    top_k = retrieved[:k]
    rel_set = set(relevant)
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / len(top_k)


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 3) -> float:
    rel_set = set(relevant)
    if not rel_set:
        return 1.0
    if k <= 0 or not retrieved:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in rel_set)
    return hits / len(rel_set)


def mean_reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    rel_set = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 3) -> float:
    rel_set = set(relevant)
    if k <= 0 or not rel_set or not retrieved:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved[:k], start=1)
        if doc_id in rel_set
    )
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(k, len(rel_set)) + 1)
    )
    return dcg / idcg if idcg > 0 else 0.0


def build_strict_sre_system_prompt(max_sentences: int = 4) -> str:
    return (
        "You are a senior Site Reliability Engineer (SRE) analyst. "
        "Answer questions based ONLY on the provided context. "
        "If the context does not contain the answer, respond with: "
        "'Not found in provided context.' "
        f"Keep answers concise (at most {max_sentences} sentences) unless asked for detail."
    )


# --- EX05 Solutions ---

def build_grounded_prompt():
    from langchain_core.prompts import ChatPromptTemplate

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer based ONLY on the Context. If insufficient, reply exactly: "
                "Not found in provided context.",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )


def extract_incident_record(raw_text: str):
    from learn._common import get_chat_model
    from learn.exercises.ex05_prompts_and_structured_output import IncidentRecord

    return get_chat_model(mock=True).with_structured_output(IncidentRecord).invoke(raw_text)


def verify_citations(answer: str, chunks: Sequence[str]) -> tuple[list[int], list[int]]:
    import re

    valid: list[int] = []
    invalid: list[int] = []
    seen_valid: set[int] = set()
    seen_invalid: set[int] = set()
    for m in re.finditer(r"\[(\d+)\]", answer):
        num = int(m.group(1))
        if 1 <= num <= len(chunks):
            if num not in seen_valid:
                seen_valid.add(num)
                valid.append(num)
        elif num not in seen_invalid:
            seen_invalid.add(num)
            invalid.append(num)
    return valid, invalid


# --- EX06 Solutions ---

def dispatch_tool_call(tool_name: str, args: dict, allowed_tools: dict[str, Callable[..., str]]) -> str:
    if tool_name not in allowed_tools:
        return f"[ERROR] Unknown tool: {tool_name}"
    return allowed_tools[tool_name](**args)


def route_after_triage(task_type: str, query: str) -> str | list[str]:
    from learn.exercises.ex06_langgraph_and_tools import FAN_OUT_TRIGGERS

    q_lower = query.lower()
    if task_type == "root_cause" and any(w in q_lower for w in FAN_OUT_TRIGGERS):
        return ["rootcause_node", "remediation_node"]
    mapping = {
        "root_cause": "rootcause_node",
        "remediation": "remediation_node",
        "runbook": "runbook_node",
        "statistics": "statistics_node",
    }
    return mapping.get(task_type, "rootcause_node")


def should_continue_loop(has_tool_calls: bool, step_count: int, max_steps: int = 4) -> str:
    return "tools" if (has_tool_calls and step_count < max_steps) else "end"


# --- EX07 Solutions ---

def sign_payload(payload: dict, secret: bytes) -> str:
    import hmac
    import hashlib
    import json

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(secret, canonical, hashlib.sha256).hexdigest()


def verify_payload(payload: dict, signature: str, secret: bytes) -> bool:
    import hmac

    expected = sign_payload(payload, secret)
    return hmac.compare_digest(expected, signature)


def authorize_request(query: str, role: str, required_perm: str) -> tuple[bool, str]:
    from learn.exercises.ex07_memory_and_zero_trust import ROLE_PERMISSIONS, _BAD_INPUT_RE

    if _BAD_INPUT_RE.search(query):
        return False, "injection_blocked"
    if required_perm not in ROLE_PERMISSIONS.get(role, set()):
        return False, "forbidden"
    return True, "ok"


def record_and_fetch_episodes(store, tenant_id: str, episode: str, limit: int = 3) -> list[str]:
    key = f"episodes:{tenant_id}"
    store.lpush(key, episode)
    store.ltrim(key, 0, limit - 1)
    return store.lrange(key, 0, limit - 1)


# --- EX08 Solutions ---

def select_model_tier(query: str) -> str:
    q = query.lower()
    if any(k in q for k in ("why", "root cause", "design", "sev-1", "runbook")):
        return "frontier"
    if any(k in q for k in ("compare", "summarize", "summarise", "difference")) or len(query) > 100:
        return "mid"
    return "nano"


class ReferenceVirtualKeyTracker:
    def __init__(self, rpm_limit: int = 3, budget_usd: float = 0.05) -> None:
        self.rpm_limit = rpm_limit
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.timestamps: list[float] = []

    def try_consume(self, now: float, est_cost_usd: float) -> tuple[bool, str]:
        self.timestamps = [ts for ts in self.timestamps if ts >= now - 60.0]
        if len(self.timestamps) >= self.rpm_limit:
            return False, "rate_limited"
        if self.spent_usd + est_cost_usd > self.budget_usd + 1e-12:
            return False, "budget_exceeded"
        self.timestamps.append(now)
        self.spent_usd += est_cost_usd
        return True, "allowed"


def summarize_spans(latencies_ms: Sequence[float], errors: int) -> dict[str, float]:
    ordered = sorted(latencies_ms)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "count": float(len(ordered)),
        "p95_ms": float(ordered[idx]),
        "error_rate": errors / len(ordered),
    }
