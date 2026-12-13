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

# fastmcp must be installed: uv add fastmcp
try:
    from fastmcp import FastMCP
except ImportError:
    raise ImportError(
        "fastmcp is not installed. Run: uv add fastmcp"
    )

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
    # Runs an SSE transport MCP server on http://localhost:8000
    # Connect Claude Desktop or Cursor to this URL as an MCP server.
    mcp.run(transport="stdio")
    # For HTTP: mcp.run(transport="sse", host="0.0.0.0", port=8000)
