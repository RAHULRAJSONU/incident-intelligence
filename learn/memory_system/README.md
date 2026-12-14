# Memory System (5-Tier Architecture)

Replaces the legacy 994-line `29_memory_system.py` monolith with three focused, offline-runnable modules:

1. [01_session_and_procedural.py](file:///C:/ws/incident-intelligence/learn/memory_system/01_session_and_procedural.py) — Redis-backed `SessionMemory` (short-term threads, TTL 24h) & `ProceduralMemory` (skills + runbooks), with automatic `InMemoryRedis` fallback.
2. [02_semantic_and_episodic.py](file:///C:/ws/incident-intelligence/learn/memory_system/02_semantic_and_episodic.py) — `SemanticMemory` (vector search), `EpisodicMemory` (structured incident records), and `LongTermMemory` (daily analytics).
3. [03_memory_orchestrator.py](file:///C:/ws/incident-intelligence/learn/memory_system/03_memory_orchestrator.py) — `MemoryOrchestrator` coordinating ingestion and query routing across all 5 memory types.

```bash
uv run python -m learn.memory_system.01_session_and_procedural --mock
uv run python -m learn.memory_system.02_semantic_and_episodic --mock
uv run python -m learn.memory_system.03_memory_orchestrator --mock
```
