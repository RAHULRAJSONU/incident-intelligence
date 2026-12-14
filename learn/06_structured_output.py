"""
CONCEPT: Structured Output — JSON & Pydantic
=============================================
Forces the LLM to return a Pydantic model instead of free text.
Uses LangChain's .with_structured_output() which injects a JSON schema
into the tool-calling API or function-calling mode.

Run: uv run python learn/06_structured_output.py
Requires: GROQ_API_KEY in .env
"""

from enum import Enum
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

try:
    from learn._common import get_chat_model, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import get_chat_model, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# 1. DEFINE THE OUTPUT SCHEMA
# ---------------------------------------------------------------------------

class SeverityLevel(str, Enum):
    SEV1 = "SEV-1"
    SEV2 = "SEV-2"
    SEV3 = "SEV-3"


class IncidentSummary(BaseModel):
    """Structured extraction of an incident postmortem."""
    incident_id: str = Field(description="Incident identifier, e.g. INC-1001")
    root_cause: str = Field(description="One-sentence root cause")
    severity: SeverityLevel = Field(description="Severity level")
    duration_minutes: int = Field(description="Outage duration in minutes", ge=0)
    services_affected: list[str] = Field(description="Names of impacted services")
    corrective_actions: list[str] = Field(
        description="List of corrective/preventive actions taken",
        min_length=1,
    )
    lessons_learned: str = Field(description="Key lesson from this incident")


class RootCauseCategory(str, Enum):
    DATABASE = "database"
    NETWORK = "network"
    DEPLOYMENT = "deployment"
    DEPENDENCY = "dependency"
    CONFIGURATION = "configuration"
    CAPACITY = "capacity"


class ClassifiedIncident(BaseModel):
    """Classification-only output — lighter schema for triage."""
    incident_id: str
    category: RootCauseCategory
    confidence: float = Field(ge=0.0, le=1.0, description="Classification confidence 0–1")
    reasoning: str = Field(description="One sentence explaining the classification")


# ---------------------------------------------------------------------------
# 2. BUILD STRUCTURED CHAINS
# ---------------------------------------------------------------------------

EXTRACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an incident analyst. Extract structured information from "
            "the incident postmortem text below. Be precise — use only information "
            "explicitly stated in the text.",
        ),
        ("human", "Postmortem:\n{text}"),
    ]
)

CLASSIFY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Classify the incident's root cause into one of the provided categories. "
            "Assign a confidence score based on how clearly the category applies.",
        ),
        ("human", "Incident text:\n{text}"),
    ]
)


POSTMORTEM_TEXT = """\
INC-1001: Customer API Latency Spike

On September 12, 2026, the customer-api service experienced a 46-minute SEV-1 outage
(14:18–15:04 UTC). HTTP p99 latency climbed to 31,400 ms and 38% of requests returned
503. Root cause: v4.18.2 introduced a JPA query on customer_sessions (18.4 M rows)
without a composite index, exhausting HikariCP pools.

Services affected: customer-api, edge-gateway.

Corrective actions:
1. Added idx_customer_sessions_tenant_state concurrently on Aurora.
2. Decoupled readiness probes from PostgreSQL health indicators (ADR-3002).
3. Capped edge-gateway retries at 2 with exponential backoff + jitter.

Lesson: DB pool exhaustion rarely stays isolated — unbounded retries convert a slow
query into systemic retry amplification.
"""


def demo_extraction() -> None:
    """Extract structured incident fields from free text."""
    llm = get_chat_model()
    # .with_structured_output() injects the JSON schema via tool-calling
    structured_llm = llm.with_structured_output(IncidentSummary)
    chain = EXTRACT_PROMPT | structured_llm

    result: IncidentSummary = chain.invoke({"text": POSTMORTEM_TEXT})

    print("=== Extracted IncidentSummary ===")
    print(f"ID:              {result.incident_id}")
    print(f"Severity:        {result.severity}")
    print(f"Duration:        {result.duration_minutes} minutes")
    print(f"Root cause:      {result.root_cause}")
    print(f"Services:        {result.services_affected}")
    print(f"Actions:")
    for action in result.corrective_actions:
        print(f"  - {action}")
    print(f"Lesson:          {result.lessons_learned}")
    print()
    # Pydantic gives us .model_dump() for free
    print("JSON repr:", result.model_dump_json(indent=2))


def demo_classification() -> None:
    """Classify incident root cause category."""
    llm = get_chat_model()
    structured_llm = llm.with_structured_output(ClassifiedIncident)
    chain = CLASSIFY_PROMPT | structured_llm

    result: ClassifiedIncident = chain.invoke({"text": POSTMORTEM_TEXT})

    print("\n=== Classification ===")
    print(f"Category:    {result.category}")
    print(f"Confidence:  {result.confidence:.0%}")
    print(f"Reasoning:   {result.reasoning}")


if __name__ == "__main__":
    print_primm_header(
        title="06 — Structured Output with Pydantic",
        subgoals=[
            "Define constrained Pydantic schemas & Enums (SeverityLevel, RootCauseCategory)",
            "Bind schemas via .with_structured_output() so invalid fields fail fast",
            "Serialize validated models cleanly to JSON",
        ],
        predict_questions=[
            "What fails if the LLM returns duration_minutes=-5 against Field(ge=0)?",
            "Why does IncidentSummary use Enum instead of plain str for severity?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: using MockChatModel.with_structured_output()]\n")
    demo_extraction()
    demo_classification()
