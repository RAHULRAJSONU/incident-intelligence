"""
Shared constants for the A2A demo.

WHAT IS DIFFERENT FROM distributed_agents/shared.py
  - No custom wire format.  Everything goes through a2a-sdk types:
    AgentCard, AgentSkill, SendMessageRequest, Message, Part.
  - Discovery uses /.well-known/agent-card.json (the A2A standard URL)
    not a hardcoded port map.
  - AgentCard declares capabilities so a client knows before connecting
    whether the agent supports streaming, push notifications, etc.
"""
from __future__ import annotations

PORTS = {
    "triage":      9101,
    "root-cause":  9102,
    "remediation": 9103,
    "runbook":     9104,
    "orchestrator":9100,
}

def base_url(name: str) -> str:
    return f"http://127.0.0.1:{PORTS[name]}"
