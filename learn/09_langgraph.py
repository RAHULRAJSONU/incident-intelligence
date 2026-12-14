"""
CONCEPT: LangGraph — Stateful Agent Graphs
==========================================
Builds a 3-node RAG agent graph:
  retrieve → grade → generate
with a conditional re-retrieval loop (self-corrective RAG).

State flows as a TypedDict through every node.

Run: uv run python learn/09_langgraph.py
Requires: GROQ_API_KEY in .env  (uses in-memory knowledge base)
"""

from __future__ import annotations

import json
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# KNOWLEDGE BASE (in-memory)
# ---------------------------------------------------------------------------

DOCS = [
    "INC-1001: HikariCP pool exhausted because v4.18.2 added unindexed JPA query on customer_sessions. Fix: add composite index, rollback to v4.18.1.",
    "INC-1002: Kafka rebalance storm caused consumer lag and duplicate fulfillment events in order-processor. Fix: increase session.timeout.ms, add idempotency key.",
    "RB-2001: HikariCP runbook — pg_terminate_backend long-running queries, temporarily reduce pool size, trigger rollback.",
    "ADR-3002: Readiness probes must NOT include downstream database health checks to prevent cascade failures.",
]


def keyword_search(query: str, top_k: int = 2) -> list[str]:
    scores = []
    for doc in DOCS:
        score = sum(1 for w in query.lower().split() if w in doc.lower())
        scores.append((score, doc))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scores[:top_k]]


# ---------------------------------------------------------------------------
# GRAPH STATE
# ---------------------------------------------------------------------------

class RagState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    retrieved_docs: list[str]
    graded_docs: list[str]
    generation: str
    attempts: int         # prevent infinite loop


# ---------------------------------------------------------------------------
# NODES
# ---------------------------------------------------------------------------

llm = get_chat_model()


def retrieve_node(state: RagState) -> RagState:
    """Retrieve candidate documents for the question."""
    print(f"  [retrieve] attempt={state.get('attempts', 0) + 1}")
    docs = keyword_search(state["question"])
    return {
        "retrieved_docs": docs,
        "attempts": state.get("attempts", 0) + 1,
    }


GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a document relevance grader. Given a question and a document, "
            "respond with JSON: {{\"relevant\": true}} or {{\"relevant\": false}}. "
            "No other output.",
        ),
        ("human", "Question: {question}\n\nDocument: {document}"),
    ]
)
grade_chain = GRADE_PROMPT | llm | StrOutputParser()


def grade_node(state: RagState) -> RagState:
    """Filter retrieved docs to only relevant ones."""
    print(f"  [grade] {len(state['retrieved_docs'])} candidates")
    graded = []
    for doc in state["retrieved_docs"]:
        response = grade_chain.invoke(
            {"question": state["question"], "document": doc}
        )
        try:
            parsed = json.loads(response.strip())
            if parsed.get("relevant"):
                graded.append(doc)
        except json.JSONDecodeError:
            # If grader output is not JSON, include the doc conservatively
            graded.append(doc)
    print(f"  [grade] {len(graded)} relevant docs kept")
    return {"graded_docs": graded}


GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an SRE incident analyst. Answer based ONLY on the context. "
            "If the context is insufficient, say 'Insufficient context.'",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}",
        ),
    ]
)
generate_chain = GENERATE_PROMPT | llm | StrOutputParser()


def generate_node(state: RagState) -> RagState:
    """Generate final answer from graded documents."""
    context = "\n\n".join(state["graded_docs"])
    print(f"  [generate] context={len(context)} chars")
    answer = generate_chain.invoke(
        {"context": context, "question": state["question"]}
    )
    return {
        "generation": answer,
        "messages": [AIMessage(content=answer)],
    }


# ---------------------------------------------------------------------------
# CONDITIONAL ROUTING
# ---------------------------------------------------------------------------

def route_after_grade(state: RagState) -> Literal["generate", "retrieve", "__end__"]:
    """If no relevant docs found and < 2 attempts, retry retrieval. Otherwise generate."""
    if state["graded_docs"]:
        return "generate"
    if state.get("attempts", 0) >= 2:
        # Give up and generate with empty context
        return "generate"
    return "retrieve"  # loop back


# ---------------------------------------------------------------------------
# BUILD GRAPH
# ---------------------------------------------------------------------------

def build_rag_graph():
    graph = StateGraph(RagState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
            "retrieve": "retrieve",
            "__end__": END,
        },
    )
    graph.add_edge("generate", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print_primm_header(
        title="09 — LangGraph Self-Corrective RAG Graph",
        subgoals=[
            "Retrieve candidate documents into shared RagState",
            "Grade each chunk for relevance and filter irrelevant docs",
            "Conditionally loop back to retrieve (up to 2 attempts) before generation",
        ],
        predict_questions=[
            "What prevents an infinite loop if keyword_search returns 0 relevant docs repeatedly?",
            "Why does RagState track both retrieved_docs and graded_docs separately?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: using MockChatModel for grading & generation]\n")
    rag_agent = build_rag_graph()

    questions = [
        "How was the HikariCP incident resolved?",
        "What is the runbook for database connection pool issues?",
        "What does ADR-3002 say about readiness probes?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Question: {q}")
        result = rag_agent.invoke(
            {
                "messages": [HumanMessage(content=q)],
                "question": q,
                "retrieved_docs": [],
                "graded_docs": [],
                "generation": "",
                "attempts": 0,
            }
        )
        print(f"Answer: {result['generation']}")
