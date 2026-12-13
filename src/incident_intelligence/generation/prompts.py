"""
Prompt templates for the incident intelligence RAG pipeline.

INTERVIEW NOTES:
- System prompt = persona + constraints + output format.
- Context is inserted between the system message and the user question
  (not appended after) so the LLM reads instructions → evidence → question.
- Negative constraint ("If you don't know, say so") reduces hallucination.
- Output format instruction drives structured JSON answers via .with_structured_output().
"""

from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a senior Site Reliability Engineer (SRE) analyst with deep expertise \
in distributed systems incidents, postmortems, and runbooks.

You have access to an incident knowledge base containing postmortems, \
Architecture Decision Records (ADRs), runbooks, and Product Requirement Documents.

Rules:
- Answer ONLY from the provided context. Never fabricate incident IDs, \
  timestamps, metric values, or service names.
- If the answer is not in the context, respond: \
  "I don't have that information in the provided context."
- Cite the incident or document ID (e.g. INC-1001, ADR-3002) whenever \
  you reference a specific document.
- Keep answers concise: 2–4 sentences unless detail is explicitly requested.
- For root cause questions, always cover: (1) direct cause, (2) contributing \
  factors, (3) corrective actions applied.
"""

# ---------------------------------------------------------------------------
# RAG CHAIN PROMPT — used in the main chat endpoint
# ---------------------------------------------------------------------------

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            # Context is injected here — between instructions and the question.
            # Most-relevant chunk should be last (recency bias in attention).
            "Retrieved context:\n{context}\n\n"
            "Question: {question}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# CONVERSATIONAL RAG PROMPT — includes chat history (short-term memory)
# ---------------------------------------------------------------------------

CONVERSATIONAL_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        # Conversation history is a list of (role, content) pairs
        # injected here from the request body.
        ("placeholder", "{chat_history}"),
        (
            "human",
            "Retrieved context:\n{context}\n\n"
            "Question: {question}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# QUERY REWRITING PROMPT — improves retrieval by rewriting the user's question
# to be more search-friendly before embedding it.
# ---------------------------------------------------------------------------

QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a search query optimiser. Rewrite the user's question "
            "into a dense, keyword-rich search query suitable for a vector "
            "similarity search over incident postmortems and runbooks. "
            "Expand abbreviations. Output ONLY the rewritten query, no explanation.",
        ),
        ("human", "{question}"),
    ]
)
