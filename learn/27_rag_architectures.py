"""
CONCEPT: RAG Architecture Variants
====================================
Five RAG architectures — each solves a different failure mode of naive RAG.

Naive RAG failure modes:
  - Retrieves wrong chunks       -> Corrective RAG, Adaptive RAG
  - Retrieved chunks are islands -> Graph RAG
  - Single knowledge source      -> Federated RAG
  - No tool use / action         -> Agentic RAG

ARCHITECTURE OVERVIEW
  Graph RAG      : Knowledge is a graph (nodes = entities, edges = relationships).
                   Query traverses the graph to gather connected facts.
                   Best for: "What connects INC-1001 to ADR-3002?" type questions.

  CRAG           : Corrective RAG. Grade retrieved chunks. If quality is low,
  (Corrective)     fall back to a web search or broader knowledge source.
                   Best for: when the vector store may not have the answer.

  Adaptive RAG   : Route the question BEFORE retrieval. Simple questions skip RAG
                   entirely (answer from memory). Complex ones use full RAG.
                   Best for: mixed workloads with many factual vs. reasoning queries.

  Agentic RAG    : The LLM decides WHETHER to retrieve, WHAT to search for, and
                   WHETHER the retrieved answer is good enough — in a loop.
                   Best for: multi-hop questions that require multiple retrievals.

  Federated RAG  : Multiple independent knowledge stores queried in parallel.
                   Results are merged before generation.
                   Best for: answers that span multiple teams/services/data sources.

Each architecture is implemented as a LangGraph StateGraph with printed traces
so you can see exactly what decision was made at each step.

Run:  uv run python learn/27_rag_architectures.py
Requires: GROQ_API_KEY in .env
"""
from __future__ import annotations

import json
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# SHARED KNOWLEDGE BASE
# ---------------------------------------------------------------------------
DOCS = {
    "INC-1001": "INC-1001 SEV-1: HikariCP pool exhausted after v4.18.2 added unindexed JPA query on customer_sessions (18.4 M rows). Duration 46 min.",
    "INC-1002": "INC-1002 SEV-2: Kafka rebalance storm after broker partition increase. Duration 2 hours. Duplicate fulfillment events.",
    "INC-1003": "INC-1003 SEV-2: Redis cache stampede after bulk TTL expiry. Thundering-herd spike on auth-service.",
    "RB-2001":  "RB-2001 HikariCP runbook: pg_terminate_backend, reduce pool size, kubectl rollout undo, monitor hikaricp_connections_pending.",
    "ADR-3002": "ADR-3002: Readiness probes MUST NOT include downstream DB health checks. Prevents cascade failures.",
    "PRD-4001": "PRD-4001: Canary rollback gates must trigger on HikariCP pending connections metric breaching threshold.",
}

def kw_retrieve(query: str, top_k: int = 2) -> list[tuple[str, str]]:
    q = query.lower()
    scored = [(sum(1 for w in q.split() if w in t.lower()), k, t) for k, t in DOCS.items()]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(k, t) for _, k, t in scored[:top_k]]


_llm = None
def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_chat_model()
    return _llm

def _ask(system: str, human: str, **kwargs) -> str:
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    return (prompt | _get_llm() | StrOutputParser()).invoke(kwargs)

def _safe(s: str) -> str:
    return s.encode("ascii", "replace").decode("ascii")


# =============================================================================
# 1. GRAPH RAG
# =============================================================================
# Knowledge is stored as a property graph, not a flat list of chunks.
# Nodes are entities (incidents, services, components, people).
# Edges are relationships (caused_by, affects, mitigated_by, references).
# A query triggers a graph traversal: find the seed nodes, then walk edges.
#
# WHY: Flat chunks lose relationships. "What rule did INC-1001 violate?"
# requires knowing INC-1001 -> violates -> ADR-3002. A chunk won't tell you that.

GRAPH = {
    # nodes
    "nodes": {
        "INC-1001":       {"type": "incident",   "severity": "SEV-1"},
        "INC-1002":       {"type": "incident",   "severity": "SEV-2"},
        "ADR-3002":       {"type": "adr",        "status": "accepted"},
        "PRD-4001":       {"type": "prd"},
        "RB-2001":        {"type": "runbook"},
        "customer-api":   {"type": "service"},
        "aurora-pg":      {"type": "database"},
        "edge-gateway":   {"type": "service"},
        "HikariCP":       {"type": "component"},
    },
    # directed edges: (from, relation, to)
    "edges": [
        ("INC-1001", "caused_by",      "aurora-pg"),
        ("INC-1001", "caused_by",      "HikariCP"),
        ("INC-1001", "affects",        "customer-api"),
        ("INC-1001", "violates",       "ADR-3002"),
        ("INC-1001", "mitigated_by",   "RB-2001"),
        ("INC-1001", "referenced_in",  "PRD-4001"),
        ("ADR-3002", "governs",        "customer-api"),
        ("PRD-4001", "governs",        "customer-api"),
        ("RB-2001",  "covers",         "HikariCP"),
    ],
}


def graph_retrieve(entity: str, depth: int = 2) -> list[str]:
    """Walk the graph from seed entity up to `depth` hops, collect doc IDs."""
    visited: set[str] = set()
    frontier = {entity}
    for _ in range(depth):
        next_frontier: set[str] = set()
        for src, rel, dst in GRAPH["edges"]:
            if src in frontier and dst not in visited:
                next_frontier.add(dst)
                visited.add(dst)
            if dst in frontier and src not in visited:
                next_frontier.add(src)
                visited.add(src)
        visited |= frontier
        frontier = next_frontier
    return [n for n in visited if n in DOCS]


def demo_graph_rag():
    print("\n--- GRAPH RAG ---")
    q = "What policies and runbooks are connected to INC-1001?"
    print(f"  Q: {q}")
    related_ids = graph_retrieve("INC-1001", depth=2)
    print(f"  Graph traversal found: {related_ids}")
    context = "\n".join(f"[{k}] {DOCS[k]}" for k in related_ids if k in DOCS)
    if not context:
        context = "No connected documents found."
    answer = _ask(
        "You are an SRE analyst. Answer based only on the provided graph context.",
        "Context:\n{context}\n\nQuestion: {question}",
        context=context, question=q,
    )
    print(f"  Answer: {_safe(answer)[:200]}")
    print("  KEY INSIGHT: Graph traversal found ADR-3002, PRD-4001, RB-2001 — all")
    print("  connected to INC-1001 through relationship edges, not keyword overlap.")


# =============================================================================
# 2. CORRECTIVE RAG (CRAG)
# =============================================================================
# After retrieval, grade every chunk.
# If ALL chunks are irrelevant -> fall back to a wider knowledge source.
# If SOME chunks are relevant  -> strip the bad ones, generate.
# If ALL chunks are relevant   -> generate normally.
#
# WHY: The vector store may not contain the answer (knowledge gap).
# Without correction, the LLM hallucinates from irrelevant chunks.

class CRAGState(TypedDict):
    question:       str
    retrieved:      list[tuple[str, str]]
    graded:         list[tuple[str, str]]
    retrieval_grade: str    # "good" | "bad" | "partial"
    answer:         str
    attempts:       int


GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     'Is this document relevant to the question? '
     'JSON only: {{"relevant": true/false, "reason": "one sentence"}}'),
    ("human", "Question: {question}\n\nDocument: {doc}"),
])

FALLBACK_KB = {
    "general-db-advice": "General: connection pool exhaustion is caused by slow queries holding connections. Fix: add indexes, reduce query time, increase pool size with caution.",
    "general-kafka":     "General: Kafka consumer lag is caused by slow consumers or rebalances. Fix: increase session.timeout.ms, reduce max.poll.records.",
}


def _grade_docs(question: str, chunks: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], str]:
    """Return (relevant_chunks, grade) where grade = 'good'|'partial'|'bad'."""
    relevant = []
    for doc_id, text in chunks:
        raw = (GRADE_PROMPT | _get_llm() | StrOutputParser()).invoke(
            {"question": question, "doc": text[:300]})
        try:
            d = json.loads(raw.strip())
            if d.get("relevant"):
                relevant.append((doc_id, text))
        except (json.JSONDecodeError, ValueError):
            relevant.append((doc_id, text))   # conservative: include on parse error

    if len(relevant) == len(chunks):
        return relevant, "good"
    elif relevant:
        return relevant, "partial"
    else:
        return [], "bad"


def build_crag_graph():
    def retrieve_node(state: CRAGState) -> CRAGState:
        retrieved = kw_retrieve(state["question"], top_k=3)
        print(f"  [CRAG retrieve] {[k for k, _ in retrieved]}")
        return {"retrieved": retrieved, "attempts": state.get("attempts", 0) + 1}

    def grade_node(state: CRAGState) -> CRAGState:
        graded, grade = _grade_docs(state["question"], state["retrieved"])
        print(f"  [CRAG grade] grade={grade}  kept={[k for k, _ in graded]}")
        if grade == "bad":
            # Augment with fallback knowledge
            fallback = [(k, t) for k, t in FALLBACK_KB.items()]
            graded = fallback
        return {"graded": graded, "retrieval_grade": grade}

    def generate_node(state: CRAGState) -> CRAGState:
        context = "\n".join(f"[{k}]\n{t}" for k, t in state["graded"])
        answer = _ask(
            "Answer based ONLY on the context. If insufficient, say so.",
            "Context:\n{context}\n\nQuestion: {question}",
            context=context, question=state["question"],
        )
        return {"answer": answer}

    g = StateGraph(CRAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade",    grade_node)
    g.add_node("generate", generate_node)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_edge("grade", "generate")
    g.add_edge("generate", END)
    return g.compile()


def demo_crag():
    print("\n--- CORRECTIVE RAG (CRAG) ---")
    crag = build_crag_graph()
    for q in [
        "What caused INC-1001?",
        "What is the best way to configure Redis for high availability?",   # not in KB
    ]:
        print(f"\n  Q: {q}")
        r = crag.invoke({"question": q, "retrieved": [], "graded": [],
                         "retrieval_grade": "", "answer": "", "attempts": 0})
        print(f"  Grade: {r['retrieval_grade']}")
        print(f"  Answer: {_safe(r['answer'])[:180]}")

    print("\n  KEY INSIGHT: When retrieval grade='bad', CRAG substitutes a fallback")
    print("  source instead of generating from irrelevant context.")


# =============================================================================
# 3. ADAPTIVE RAG
# =============================================================================
# Classify the question BEFORE retrieval to decide which path to take:
#   simple factual  -> answer from model memory (no retrieval)
#   knowledge-based -> standard RAG
#   complex/multi-hop -> agentic RAG (multiple retrievals)
#
# WHY: Not every question needs retrieval. Routing avoids wasted tokens.

class AdaptiveState(TypedDict):
    question:   str
    route:      str    # "memory" | "rag" | "agentic"
    answer:     str


ROUTE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     'Route this question. Respond with one word: memory | rag | agentic\n'
     'memory  = general knowledge, no domain data needed\n'
     'rag     = needs specific incident/runbook data from the knowledge base\n'
     'agentic = multi-hop, needs multiple lookups or external tools'
    ),
    ("human", "{question}"),
])


def build_adaptive_graph():
    def route_node(state: AdaptiveState) -> AdaptiveState:
        chain = ROUTE_PROMPT | _get_llm() | StrOutputParser()
        route = chain.invoke({"question": state["question"]}).strip().lower().split()[0]
        route = route if route in {"memory", "rag", "agentic"} else "rag"
        print(f"  [Adaptive route] -> {route}")
        return {"route": route}

    def memory_node(state: AdaptiveState) -> AdaptiveState:
        print("  [Adaptive path] memory (no retrieval)")
        answer = _ask(
            "You are an SRE expert. Answer from general knowledge.",
            "{question}", question=state["question"])
        return {"answer": answer}

    def rag_node(state: AdaptiveState) -> AdaptiveState:
        print("  [Adaptive path] standard RAG")
        chunks = kw_retrieve(state["question"], top_k=3)
        context = "\n".join(f"[{k}]\n{t}" for k, t in chunks)
        answer = _ask(
            "Answer based ONLY on the context.",
            "Context:\n{context}\n\nQuestion: {question}",
            context=context, question=state["question"])
        return {"answer": answer}

    def agentic_node(state: AdaptiveState) -> AdaptiveState:
        print("  [Adaptive path] agentic (multi-hop)")
        # First hop: get incident summary
        hop1 = kw_retrieve(state["question"], top_k=2)
        ctx1  = "\n".join(f"[{k}]\n{t}" for k, t in hop1)
        # Extract entities to look up next
        entities = _ask(
            "List the document IDs (e.g. INC-1001, ADR-3002) mentioned in this context. One per line.",
            "{ctx}", ctx=ctx1)
        # Second hop: retrieve those entities explicitly
        second_ids = [e.strip() for e in entities.split("\n") if e.strip() in DOCS]
        ctx2 = "\n".join(f"[{k}]\n{DOCS[k]}" for k in second_ids)
        combined = ctx1 + "\n" + ctx2
        answer = _ask(
            "Answer based ONLY on the context.",
            "Context:\n{context}\n\nQuestion: {question}",
            context=combined, question=state["question"])
        return {"answer": answer}

    def choose_path(state: AdaptiveState) -> str:
        return state["route"]

    g = StateGraph(AdaptiveState)
    g.add_node("route",   route_node)
    g.add_node("memory",  memory_node)
    g.add_node("rag",     rag_node)
    g.add_node("agentic", agentic_node)
    g.set_entry_point("route")
    g.add_conditional_edges("route", choose_path,
                             {"memory": "memory", "rag": "rag", "agentic": "agentic"})
    for node in ["memory", "rag", "agentic"]:
        g.add_edge(node, END)
    return g.compile()


def demo_adaptive():
    print("\n--- ADAPTIVE RAG ---")
    adaptive = build_adaptive_graph()
    for q in [
        "What is exponential backoff?",                                    # memory
        "What was the root cause of INC-1001?",                           # rag
        "What policies and runbooks are connected to the HikariCP incident?",  # agentic
    ]:
        print(f"\n  Q: {q}")
        r = adaptive.invoke({"question": q, "route": "", "answer": ""})
        print(f"  Route : {r['route']}")
        print(f"  Answer: {_safe(r['answer'])[:180]}")

    print("\n  KEY INSIGHT: Adaptive RAG avoids retrieval for general-knowledge")
    print("  questions, saving tokens and latency. The router runs BEFORE retrieval.")


# =============================================================================
# 4. AGENTIC RAG
# =============================================================================
# The LLM is in the driver's seat. It decides:
#   - Whether to retrieve at all
#   - What to search for (can reformulate the query)
#   - Whether the retrieved answer is sufficient
#   - Whether to do a follow-up search
#
# This is the architecture when you have @tool search_knowledge_base.
# See learn/08_agent_tools.py for the full agent loop.
# Here we show the key difference: the LLM writes its own search queries.

class AgenticRAGState(TypedDict):
    question:    str
    search_queries: list[str]      # queries the agent issued
    retrieved_chunks: list[str]   # all retrieved content
    answer:      str
    satisfied:   bool
    iterations:  int


PLAN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a search strategist. Given a question, write 1-2 targeted search queries "
     "to find the answer in an incident knowledge base. One query per line. "
     "No explanations — just the queries."),
    ("human", "{question}"),
])

SATISFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     'Is the retrieved context sufficient to answer the question fully? '
     'JSON: {{"sufficient": true/false, "missing": "what is missing (or empty string)"}}'),
    ("human", "Question: {question}\n\nContext so far:\n{context}"),
])


def build_agentic_rag():
    def plan_node(state: AgenticRAGState) -> AgenticRAGState:
        chain = PLAN_PROMPT | _get_llm() | StrOutputParser()
        queries_raw = chain.invoke({"question": state["question"]})
        queries = [q.strip() for q in queries_raw.strip().split("\n") if q.strip()][:2]
        print(f"  [Agentic plan] search queries: {queries}")
        return {"search_queries": queries, "iterations": state.get("iterations", 0) + 1}

    def retrieve_node(state: AgenticRAGState) -> AgenticRAGState:
        all_chunks: list[str] = list(state.get("retrieved_chunks", []))
        for query in state["search_queries"]:
            for doc_id, text in kw_retrieve(query, top_k=2):
                chunk = f"[{doc_id}]\n{text}"
                if chunk not in all_chunks:
                    all_chunks.append(chunk)
        print(f"  [Agentic retrieve] {len(all_chunks)} chunks total")
        return {"retrieved_chunks": all_chunks}

    def assess_node(state: AgenticRAGState) -> AgenticRAGState:
        context = "\n\n".join(state["retrieved_chunks"])[:1500]
        raw = (SATISFY_PROMPT | _get_llm() | StrOutputParser()).invoke(
            {"question": state["question"], "context": context})
        try:
            d = json.loads(raw.strip())
            satisfied = bool(d.get("sufficient"))
            missing   = d.get("missing", "")
        except (json.JSONDecodeError, ValueError):
            satisfied, missing = True, ""
        print(f"  [Agentic assess] satisfied={satisfied}  missing='{missing[:60]}'")
        if not satisfied and missing:
            # Plan a follow-up search for the missing information
            return {"satisfied": satisfied, "search_queries": [missing]}
        return {"satisfied": satisfied}

    def generate_node(state: AgenticRAGState) -> AgenticRAGState:
        context = "\n\n".join(state["retrieved_chunks"])
        answer = _ask(
            "Answer based ONLY on the context.",
            "Context:\n{context}\n\nQuestion: {question}",
            context=context, question=state["question"])
        return {"answer": answer}

    def should_retrieve_more(state: AgenticRAGState) -> str:
        if not state.get("satisfied") and state.get("iterations", 0) < 2:
            return "retrieve"
        return "generate"

    g = StateGraph(AgenticRAGState)
    g.add_node("plan",     plan_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("assess",   assess_node)
    g.add_node("generate", generate_node)
    g.set_entry_point("plan")
    g.add_edge("plan",     "retrieve")
    g.add_edge("retrieve", "assess")
    g.add_conditional_edges("assess", should_retrieve_more,
                             {"retrieve": "plan", "generate": "generate"})
    g.add_edge("generate", END)
    return g.compile()


def demo_agentic():
    print("\n--- AGENTIC RAG ---")
    arag = build_agentic_rag()
    q = "What policies did INC-1001 violate and what runbook covers it?"
    print(f"  Q: {q}")
    r = arag.invoke({"question": q, "search_queries": [], "retrieved_chunks": [],
                     "answer": "", "satisfied": False, "iterations": 0})
    print(f"  Iterations: {r['iterations']}")
    print(f"  Answer: {_safe(r['answer'])[:220]}")
    print("\n  KEY INSIGHT: The LLM formulated its own search queries and assessed")
    print("  whether the results were sufficient before generating.")


# =============================================================================
# 5. FEDERATED RAG
# =============================================================================
# Multiple independent knowledge stores, queried IN PARALLEL.
# Each store owns a domain: incidents, runbooks, ADRs, PRDs.
# Results are merged and de-duplicated before generation.
#
# WHY: In large orgs, knowledge is siloed. SRE owns runbooks, Engineering owns
# ADRs, Product owns PRDs. Federated RAG unifies them without centralising the data.

STORES = {
    "incidents": {k: v for k, v in DOCS.items() if k.startswith("INC")},
    "runbooks":  {k: v for k, v in DOCS.items() if k.startswith("RB")},
    "adrs":      {k: v for k, v in DOCS.items() if k.startswith("ADR")},
    "prds":      {k: v for k, v in DOCS.items() if k.startswith("PRD")},
}


def federated_retrieve(query: str, top_k_per_store: int = 1) -> dict[str, list[tuple[str,str]]]:
    """Query every store independently (would be parallel HTTP calls in production)."""
    results: dict[str, list[tuple[str, str]]] = {}
    for store_name, store_docs in STORES.items():
        q = query.lower()
        scored = [(sum(1 for w in q.split() if w in t.lower()), k, t)
                  for k, t in store_docs.items()]
        scored.sort(key=lambda x: x[0], reverse=True)
        results[store_name] = [(k, t) for _, k, t in scored[:top_k_per_store] if _ > 0]
    return results


def demo_federated():
    print("\n--- FEDERATED RAG ---")
    q = "What incident violated ADR-3002 and what runbook applies?"
    print(f"  Q: {q}")

    store_results = federated_retrieve(q, top_k_per_store=2)
    print("  Retrieved per store:")
    all_chunks: list[tuple[str, str]] = []
    for store, chunks in store_results.items():
        ids = [k for k, _ in chunks]
        print(f"    {store:<12}: {ids}")
        all_chunks.extend(chunks)

    # De-duplicate by doc_id
    seen: set[str] = set()
    unique_chunks = []
    for doc_id, text in all_chunks:
        if doc_id not in seen:
            seen.add(doc_id)
            unique_chunks.append((doc_id, text))

    context = "\n".join(f"[{k}]\n{t}" for k, t in unique_chunks)
    answer = _ask(
        "Answer based ONLY on the context from multiple knowledge stores.",
        "Context:\n{context}\n\nQuestion: {question}",
        context=context, question=q)
    print(f"\n  Merged context from {len(unique_chunks)} docs across {len(STORES)} stores")
    print(f"  Answer: {_safe(answer)[:220]}")
    print("\n  KEY INSIGHT: Each store (incidents, runbooks, ADRs, PRDs) is owned")
    print("  by a different team. Federated RAG queries them in parallel without")
    print("  moving data to a central store.")


# =============================================================================
# COMPARISON TABLE
# =============================================================================
def print_comparison():
    print(f"\n{'='*68}")
    print("  ARCHITECTURE COMPARISON")
    print(f"{'='*68}")
    print("""
  Architecture   | Solves                  | Graph shape          | When to use
  ---------------+-------------------------+----------------------+------------------
  Naive RAG      | General Q&A             | Linear               | Baseline
  Graph RAG      | Relationship queries    | Graph traversal      | Connected entities
  CRAG           | Knowledge gaps          | Retrieve->Grade->Fix | Incomplete KB
  Adaptive RAG   | Mixed query types       | Route->branch        | High-volume, varied
  Agentic RAG    | Multi-hop, complex      | Loop with LLM ctrl   | Deep investigations
  Federated RAG  | Multi-source, siloed    | Parallel fan-out     | Multi-team orgs

  DECISION TREE:
    Are entities related in a graph?               -> Graph RAG
    KB might be incomplete?                        -> CRAG
    Many simple questions mixed with complex?      -> Adaptive RAG
    Multi-hop ("what connects X to Y")?            -> Agentic RAG
    Data lives in multiple independent stores?     -> Federated RAG
    All of the above in one system?                -> Combine them:
      Adaptive routes to Agentic which uses Federated stores.
""")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print_primm_header(
        title="27 — Advanced RAG Architectures (Graph, CRAG, Adaptive, Agentic, Federated)",
        subgoals=[
            "Contrast 5 RAG topologies matched to query & data structure",
            "Execute Graph RAG traversal, CRAG grading, Adaptive routing, Agentic loops, and Federated fan-out",
            "Choose the minimal architecture from the decision matrix",
        ],
        predict_questions=[
            "When does Graph RAG succeed where flat vector top-k retrieval fails?",
            "What distinguishes CRAG (Corrective RAG) from Adaptive RAG?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: running all 5 RAG architectures]\n")
    demo_graph_rag()
    demo_crag()
    demo_adaptive()
    demo_agentic()
    demo_federated()
    print_comparison()
