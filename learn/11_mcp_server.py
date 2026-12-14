"""
CONCEPT: MCP Server with FastMCP
=================================
Exposes the incident knowledge base as an MCP server.
Any MCP-compatible client (Claude Desktop, Cursor, custom agents) can call these tools.

FastMCP wraps a FastAPI application under the hood. Tools, resources, and prompts
are defined with simple decorators — the same mental model as FastAPI routes.

Run the server: uv run python learn/11_mcp_server.py
Test with MCP Inspector: npx @modelcontextprotocol/inspector python learn/11_mcp_server.py

Requires: pip install fastmcp
"""

from __future__ import annotations

import json
from typing import Any

try:
    from learn._common import is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import is_mock_mode, print_primm_header

# fastmcp can be installed with: uv sync --extra learn
try:
    from fastmcp import FastMCP
    _HAS_FASTMCP = True
except ImportError:
    _HAS_FASTMCP = False

    class FastMCP:  # type: ignore[no-redef]
        """Lightweight offline stand-in so MCP tools/resources/prompts can be tested without fastmcp."""

        def __init__(self, name: str, instructions: str = "") -> None:
            self.name = name
            self.instructions = instructions
            self.tools: dict[str, Any] = {}
            self.resources: dict[str, Any] = {}
            self.prompts: dict[str, Any] = {}

        def tool(self):
            def _dec(fn):
                self.tools[fn.__name__] = fn
                return fn
            return _dec

        def resource(self, uri: str):
            def _dec(fn):
                self.resources[uri] = fn
                return fn
            return _dec

        def prompt(self):
            def _dec(fn):
                self.prompts[fn.__name__] = fn
                return fn
            return _dec

        def run(self, transport: str = "stdio", **kwargs: Any) -> None:
            print(f"[Offline MockFastMCP '{self.name}'] Registered {len(self.tools)} tools, {len(self.resources)} resources.")

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# IN-MEMORY KNOWLEDGE BASE
# ---------------------------------------------------------------------------

INCIDENTS: dict[str, dict[str, Any]] = {
    "INC-1001": {
        "title": "Customer API latency spike — HikariCP exhaustion",
        "severity": "SEV-1",
        "service": "customer-api",
        "root_cause": "Unindexed JPA query on customer_sessions (18.4 M rows).",
        "fix": "Composite index + rollback to v4.18.1.",
        "tags": ["database", "hikaricp"],
    },
    "INC-1002": {
        "title": "Kafka consumer lag and duplicate fulfillment events",
        "severity": "SEV-2",
        "service": "order-processor",
        "root_cause": "Kafka rebalance storm after partition increase.",
        "fix": "Increase session.timeout.ms, add idempotency key.",
        "tags": ["kafka", "rebalance"],
    },
    "INC-1003": {
        "title": "Auth service Redis cache stampede",
        "severity": "SEV-2",
        "service": "auth-service",
        "root_cause": "Bulk TTL expiry causing thundering-herd.",
        "fix": "Jitter TTLs, probabilistic early expiration.",
        "tags": ["redis", "cache"],
    },
}


# ---------------------------------------------------------------------------
# PYDANTIC SCHEMAS FOR TOOL INPUTS / OUTPUTS
# ---------------------------------------------------------------------------

class SearchResult(BaseModel):
    incident_id: str
    title: str
    severity: str
    root_cause: str


class IncidentDetail(BaseModel):
    incident_id: str
    title: str
    severity: str
    service: str
    root_cause: str
    fix: str
    tags: list[str]


# ---------------------------------------------------------------------------
# MCP SERVER
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="incident-intelligence",
    instructions="SRE incident knowledge base. Search postmortems, retrieve details, and query statistics.",
)


# --- TOOL -------------------------------------------------------------------

@mcp.tool()
def search_incidents(query: str) -> list[SearchResult]:
    """
    Search incident postmortems by keyword.
    Returns the most relevant incidents matching the query.
    """
    q = query.lower()
    results = []
    for inc_id, inc in INCIDENTS.items():
        if any(w in inc["root_cause"].lower() or w in " ".join(inc["tags"]) for w in q.split()):
            results.append(
                SearchResult(
                    incident_id=inc_id,
                    title=inc["title"],
                    severity=inc["severity"],
                    root_cause=inc["root_cause"],
                )
            )
    return results or [
        SearchResult(
            incident_id=k,
            title=v["title"],
            severity=v["severity"],
            root_cause=v["root_cause"],
        )
        for k, v in INCIDENTS.items()
    ]


@mcp.tool()
def get_incident(incident_id: str) -> IncidentDetail:
    """Retrieve full details of a specific incident by ID (e.g. INC-1001)."""
    inc = INCIDENTS.get(incident_id.upper())
    if not inc:
        raise ValueError(f"Incident {incident_id} not found")
    return IncidentDetail(incident_id=incident_id.upper(), **inc)


@mcp.tool()
def severity_distribution() -> dict[str, int]:
    """Return count of incidents grouped by severity level."""
    from collections import Counter
    return dict(Counter(inc["severity"] for inc in INCIDENTS.values()))


# --- RESOURCE ---------------------------------------------------------------
# Resources expose data the LLM can read without calling a tool.

@mcp.resource("incidents://all")
def list_all_incidents() -> str:
    """Full incident registry — returns all incidents as JSON."""
    return json.dumps(INCIDENTS, indent=2)


@mcp.resource("incidents://{incident_id}")
def get_incident_resource(incident_id: str) -> str:
    """Retrieve a single incident document by ID."""
    inc = INCIDENTS.get(incident_id.upper())
    if not inc:
        return json.dumps({"error": f"Incident {incident_id} not found"})
    return json.dumps({**inc, "id": incident_id.upper()}, indent=2)


# --- PROMPT -----------------------------------------------------------------
# Prompts expose reusable prompt templates the LLM client can use.

@mcp.prompt()
def incident_analysis_prompt(incident_id: str) -> str:
    """Generate a structured analysis prompt for a given incident."""
    inc = INCIDENTS.get(incident_id.upper(), {})
    return f"""\
Analyse incident {incident_id}:

Title: {inc.get('title', 'Unknown')}
Root cause: {inc.get('root_cause', 'Unknown')}
Fix applied: {inc.get('fix', 'Unknown')}

Please provide:
1. A 2-sentence technical explanation of why this happened
2. Three preventive measures to avoid recurrence
3. Similar incidents this pattern applies to
"""


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print_primm_header(
        title="11 — MCP Server with FastMCP",
        subgoals=[
            "Define typed @mcp.tool() actions with Pydantic return schemas",
            "Expose read-only @mcp.resource() URIs and @mcp.prompt() templates",
            "Exercise tool/resource/prompt handlers cleanly in --mock self-test mode",
        ],
        predict_questions=[
            "When should a capability be an @mcp.resource vs an @mcp.tool?",
            "Why does get_incident raise ValueError on unknown IDs instead of returning None?",
        ],
    )
    if is_mock_mode() or not _HAS_FASTMCP:
        print("[Offline --mock mode: verifying MCP tools, resources & prompts directly]")
        hits = search_incidents("hikaricp")
        print("  search_incidents('hikaricp') ->", [h.incident_id for h in hits])
        detail = get_incident("INC-1001")
        print("  get_incident('INC-1001') ->", detail.severity, detail.service)
        print("  severity_distribution() ->", severity_distribution())
        print("  resource incidents://INC-1001 ->", len(get_incident_resource("INC-1001")), "chars")
        print("  prompt snippet ->", incident_analysis_prompt("INC-1001").splitlines()[0])
    else:
        mcp.run(transport="stdio")
