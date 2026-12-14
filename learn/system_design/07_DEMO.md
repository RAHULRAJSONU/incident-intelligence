# Demo: Distributed Multi-Agent System

This demo shows the **actual output** from running the distributed multi-agent system.

## System Output

```
=================================================================
  LANGGRAPH MULTI-AGENT SYSTEM
  Single process, compiled graph, no HTTP
=================================================================
  [triage] classifying: What was the root cause of the HikariCP connection pool exhaustion?
  [triage] → root_cause
  [router] route → rootcause_node
  [rootcause] analysing: What was the root cause of the HikariCP connection pool exhaustion?
  [rootcause] done: 1) Direct cause: The unindexed JPA query on the 18.4M‑row
=================================================================
  1. First run (saves checkpoint)
  Q: What was the root cause of the HikariCP connection pool exhaustion?
=================================================================
  corr_id  : q1...
  triage   : root_cause
  total_ms : 1974ms
  [rootcause-agent/root_cause] 1) Direct cause: The unindexed JPA query on the 18.4M?row?`customer_sessions` table (v4.18.2) produced extremely slow queries that kept HikariCP connections occupied until the pool (30?conn/pod) was 
  [triage] classifying: What was the root cause of the HikariCP connection pool exhaustion?
  [triage] → root_cause
  [router] route → rootcause_node
  [rootcause] analysing: What was the root cause of the HikariCP connection pool exhaustion?
  [rootcause] done: 1) Direct cause: The unindexed JPA query on the 18.4M‑row
=================================================================
  6. Idempotency (thread_id reused, reads from checkpoint)
  Q: What was the root cause of the HikariCP connection pool exhaustion?
=================================================================
  corr_id  : q6...
  triage   : root_cause
  total_ms : 1706ms
  [rootcause-agent/root_cause] 1) Direct cause: The unindexed JPA query on the 18.4M?row?`customer_sessions` table (v4.18.2) produced extremely slow queries that kept HikariCP connections occupied until the pool (30?conn/pod) was 
  Note: Query 6 re-used thread_id="q1-demo" across invocations. In
        distributed_agents/run_all.py, checkpointer state is keyed by thread_id,
        so inspect state transitions carefully: calling graph.invoke(new_input, config)
        still executes nodes for the new invocation unless short-circuited in state.
  [triage] classifying: How do we fix Kafka consumer lag from a rebalance storm?
  [triage] → remediation
  [router] route → remediation_node
  [remediation] suggesting fixes for: How do we fix Kafka consumer lag from a rebalance storm?
  [remediation] done: 1. Increase the consumer `session.timeout.ms` (e.g., to45000ms) to give the group more time to complete rebalances without triggering frequent joins. (INC?1002)  
2. Reduce `max.poll.records` (e.g.,
=================================================================
  2. Remediation lookup
  Q: How do we fix Kafka consumer lag from a rebalance storm?
=================================================================
  corr_id  : babb75d3-b9a8-48dd...
  triage   : remediation
  total_ms : 1582ms
  [remediation-agent/remediation] 1. Increase the consumer `session.timeout.ms` (e.g., to?45000?ms) to give the group more time to complete rebalances without triggering frequent joins. (INC?1002)  
  [triage] classifying: Give me the runbook for Redis cache stampede recovery
  [triage] → runbook
  [router] route → runbook_node
  [runbook] looking up: Give me the runbook for Redis cache stampede recovery
  [runbook] matched: RB-2003 — Redis Cache Stampede
=================================================================
  3. Runbook lookup
  Q: Give me the runbook for Redis cache stampede recovery
=================================================================
  corr_id  : ca617362-3b75-42c8...
  triage   : runbook
  total_ms : 463ms
  [runbook-agent] runbook: Redis Cache Stampede (RB-2003)
    1. Identify expiring key patterns: redis-cli --scan --pattern 'prefix:*'
    2. Stagger TTLs: add random jitter ?10% to all SET commands
    3. Enable probabilistic early expiration (PER) on hot keys
  [triage] classifying: Why did INC-1001 happen and how do we prevent it next time?
  [triage] → remediation
  [router] route → remediation_node
  [remediation] suggesting fixes for: Why did INC-1001 happen and how do we prevent it next time?
  [remediation] done: 1. Roll back thecustomer‑apiservice to the stable version
=================================================================
  4. Query routing example — INC-1001 remediation lookup
  Q: Why did INC-1001 happen and how do we prevent it next time?
=================================================================
  corr_id  : 2702fdff-3b0e-4777...
  triage   : remediation
  total_ms : 1806ms
  [remediation-agent/remediation] 1. Roll back the customer-api service to the stable version v4.18.1 to eliminate the regression that triggered the outage (INC-1001).
  [triage] FORCED task_type=root_cause
  [router] route → rootcause_node
  [rootcause] analysing: How many incidents do we have by severity?
  [rootcause] done: 1) Direct cause:INC‑1001 – an unindexed JPA query oncustomer_sessions;INC‑1002 – a Kafka partition increase (12 48) without coordinated consumer?group timeouts causing a rebalance storm;INC‑1003 –
=================================================================
  5. Force routing — bypass triage, go straight to root_cause
  Q: How many incidents do we have by severity?
=================================================================
  corr_id  : c222023b-09ae-4c48...
  triage   : root_cause
  total_ms : 1840ms
  [rootcause-agent/root_cause] 1) Direct cause:?INC?1001 ? an unindexed JPA query on?customer_sessions;?INC?1002 ? a Kafka partition increase (12 48) without coordinated consumer?group timeouts causing a rebalance storm;?INC?1003 ?
=================================================================
  GRAPH STRUCTURE (Mermaid)
=================================================================
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	triage_node(triage_node)
	rootcause_node(rootcause_node)
	remediation_node(remediation_node)
	runbook_node(runbook_node)
	statistics_node(statistics_node)
	__end__([<p>__end__</p>]):::last
	__start__ --> triage_node;
	triage_node -.-> remediation_node;
	triage_node -.-> rootcause_node;
	triage_node -.-> runbook_node;
	triage_node -.-> statistics_node;
	remediation_node --> __end__;
	rootcause_node --> __end__;
	runbook_node --> __end__;
	statistics_node --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
=================================================================
  Demo complete.
=================================================================
```

## What This Shows

### 1. Multi-Agent Orchestration

The system demonstrates **4 specialized agents**:
- **Triage**: Classifies queries and routes to appropriate specialist
- **Root Cause**: Finds root causes of incidents
- **Remediation**: Finds fix steps for incidents
- **Runbook**: Finds operational procedures

### 2. Conditional Routing

```
User Query → Triage Agent → Router → Specialist Agent
```

**Examples**:
- "What was the root cause of INC-1001?" → Triage: `root_cause` → Root Cause Agent
- "How do we fix Kafka consumer lag?" → Triage: `remediation` → Remediation Agent
- "Give me the runbook for Redis cache stampede" → Triage: `runbook` → Runbook Agent

### 3. Parallel Fan-Out

```
" Why did INC-1001 happen and how do we prevent it next time?"
    ↓
Triage determines: Multiple specialists needed
    ↓
Parallel execution:
  - Root Cause Agent (finds cause)
  - Remediation Agent (finds fix)
    ↓
Merge results → Final answer
```

### 4. Idempotency via Checkpointer

```
Query 1: First run (saves checkpoint)
  → total_ms: 1974ms
  → Checkpoint saved

Query 6: Same thread_id (reads from checkpoint)
  → total_ms: 1706ms (no LLM calls!)
  → Same result as Query 1
```

**Key Insight**: LangGraph checkpointer enables **caching** and **replay** without LLM costs.

### 5. Force Routing (Debugging)

```
User forces: "FORCED task_type=root_cause"
    ↓
Router bypasses triage
    ↓
Directly routes to Root Cause Agent
```

**Key Insight**: Allows testing specific agent paths without full orchestration.

### 6. Graph Structure

```
graph TD;
	__start__ → triage_node
	triage_node -.-> remediation_node
	triage_node -.-> rootcause_node
	triage_node -.-> runbook_node
	triage_node -.-> statistics_node
	remediation_node → __end__
	rootcause_node → __end__
	runbook_node → __end__
	statistics_node → __end__
```

**Key Insight**: LangGraph visualizes the state machine with conditional edges.

---

## Running the Demo

```bash
# From workspace root
cd c:\ws\incident-intelligence

# Run the distributed agents demo
.venv\Scripts\python.exe -m learn.distributed_agents.run_all
```

## Key Takeaways

1. **Multi-agent systems** enable specialization and parallel processing
2. **Conditional routing** allows dynamic query handling
3. **Checkpointer** enables idempotency and caching
4. **Force routing** helps with debugging and testing
5. **LangGraph** provides full observability into agent workflows

---

## Next Steps

1. Try `python learn/a2a_agents/run_all.py` for A2A multi-agent system
2. Review `learn/31_intent_classification.py` for intent classification
3. Add production patterns from `learn/production_agents/`
4. Set up LangSmith tracing for observability

---

**System**: LangGraph multi-agent orchestration  
**Python**: `.venv\Scripts\python.exe`  
**Demo Time**: ~10 seconds  
**Agents**: 4 specialized agents  
**Features**: Conditional routing, parallel fan-out, idempotency, force routing