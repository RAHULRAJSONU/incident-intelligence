"""
CONCEPT: Prompt Engineering
===========================
Demonstrates five prompt engineering techniques on the incident intelligence
domain. Run with:
  uv run python learn/02_prompts.py
  uv run python learn/02_prompts.py --mock   # offline deterministic mode

Requires: GROQ_API_KEY in .env (unless --mock is used)
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

try:
    from learn._common import get_chat_model, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, print_primm_header

# ---------------------------------------------------------------------------
# 1. SYSTEM PROMPT — role + constraints + output format
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a senior Site Reliability Engineer (SRE) analyst with expertise in \
distributed systems incidents.

Your job is to analyse incident postmortems and answer questions \
based ONLY on the provided context.

Rules:
- If the answer is not in the context, say "I don't have that information."
- Never fabricate incident IDs, timestamps, or metric values.
- Keep answers concise: 2–4 sentences unless asked for detail.
- Always mention the root cause and any corrective actions when available.
"""

# ---------------------------------------------------------------------------
# 2. FEW-SHOT PROMPTING — provide worked examples to steer format
# ---------------------------------------------------------------------------

FEW_SHOT_EXAMPLES = [
    {
        "question": "What caused the HikariCP exhaustion in INC-1001?",
        "answer": (
            "Root cause: v4.18.2 introduced a JPA query on `customer_sessions` "
            "(18.4 M rows) without a composite B-tree index, holding DB connections "
            "open far longer than expected. This exhausted HikariCP's 30-connection "
            "pool per pod. Corrective action: added `idx_customer_sessions_tenant_state` "
            "concurrently on Aurora."
        ),
    },
    {
        "question": "How long did the INC-1001 outage last?",
        "answer": (
            "46 minutes — from 14:18 UTC to 15:04 UTC on September 12, 2026."
        ),
    },
]

example_prompt = ChatPromptTemplate.from_messages(
    [("human", "{question}"), ("ai", "{answer}")]
)
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=FEW_SHOT_EXAMPLES,
)

# ---------------------------------------------------------------------------
# 3. CHAIN-OF-THOUGHT (zero-shot CoT)
# ---------------------------------------------------------------------------

COT_SUFFIX = "\n\nThink step by step before giving your final answer."

# ---------------------------------------------------------------------------
# 4. RAG PROMPT — grounding template
# ---------------------------------------------------------------------------

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        few_shot_prompt,
        (
            "human",
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer based only on the context above.",
        ),
    ]
)

# ---------------------------------------------------------------------------
# 5. NEGATIVE CONSTRAINT — prevent hallucination on missing data
# ---------------------------------------------------------------------------

STRICT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            SYSTEM_PROMPT
            + "\n\nIMPORTANT: If the context does not contain the answer, "
            "respond with exactly: 'Not found in provided context.'",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


# ---------------------------------------------------------------------------
# DEMO — run each technique and compare outputs
# ---------------------------------------------------------------------------

SAMPLE_CONTEXT = """\
INC-1001 Summary: Deployment of customer-api v4.18.2 introduced an unindexed
PostgreSQL lookup that triggered HikariCP connection pool saturation, gateway
retry amplification, and cascading Kubernetes readiness probe failures.
Duration: 14:18 UTC to 15:04 UTC (46 minutes). SEV-1.
Root cause: unindexed JPA query on customer_sessions (18.4 million rows).
Resolution: rollback to v4.18.1, added composite index, decoupled readiness probes.
"""


def demo_basic() -> None:
    """Technique 1: basic system + user message."""
    llm = get_chat_model()
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{SAMPLE_CONTEXT}\n\nWhat was the root cause of INC-1001?"),
    ]
    response = llm.invoke(messages)
    print("=== Basic system prompt ===")
    print(response.content)
    print()


def demo_rag_prompt() -> None:
    """Technique 2: RAG prompt template with few-shot examples."""
    llm = get_chat_model()
    chain = RAG_PROMPT | llm
    response = chain.invoke(
        {
            "context": SAMPLE_CONTEXT,
            "question": "How was the retry amplification problem addressed?",
        }
    )
    print("=== RAG prompt with few-shot ===")
    print(response.content)
    print()


def demo_negative_constraint() -> None:
    """Technique 3: negative constraint — ask something NOT in context."""
    llm = get_chat_model()
    chain = STRICT_PROMPT | llm
    response = chain.invoke(
        {
            "context": SAMPLE_CONTEXT,
            "question": "What was the MTTR for INC-1002?",  # not in context
        }
    )
    print("=== Negative constraint (out-of-context question) ===")
    print(response.content)  # should say "Not found in provided context."
    print()


if __name__ == "__main__":
    print_primm_header(
        "02 — Prompt Engineering (PRIMM)",
        subgoals=[
            "Define role + rules (System Prompt)",
            "Shape output format via Few-Shot examples",
            "Enforce abstention on missing context (Negative Constraint)",
        ],
        predict_questions=[
            "What happens when demo_negative_constraint() asks about INC-1002 using INC-1001 context?",
            "Why does STRICT_PROMPT append an exact fallback string instead of only saying 'be accurate'?",
        ],
    )
    demo_basic()
    demo_rag_prompt()
    demo_negative_constraint()
