# Agent Architectures

## Core Concepts

### What is an Agent?

An **agent** is an autonomous system that:
1. **Perceives** its environment (user queries, tool outputs)
2. **Reasons** about goals and plans (LLM prompt)
3. **Actuates** on the environment (tool calls, API requests)

```
┌─────────────────────────────────────────────────────────┐
│                     AGENT LOOP                           │
│                                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐          │
│  │ PERCEIVE │ →  │ REASON   │ →  │ ACTUATE  │          │
│  │ (Input)  │    │ (LLM)    │    │ (Tools)  │          │
│  └──────────┘    └──────────┘    └──────────┘          │
│         │              │              │                 │
│         └──────────────┴──────────────┘                 │
│                │               │                        │
│                ▼               ▼                        │
│           Environment      Actions                      │
└─────────────────────────────────────────────────────────┘
```

### Why Agent Architectures?

| Pattern | Use Case | Latency | Complexity |
|---------|----------|---------|------------|
| ReACT | Sequential tool use | High | Low |
| ReWOO | Parallel tools | Low | Medium |
| LangGraph | State machines | Medium | High |
| Multi-Agent | Specialized tasks | Variable | High |

---

## Pattern 1: ReACT (Reasoning + Acting)

**How it works:**
1. **Thought**: LLM analyzes query, decides on tool
2. **Action**: LLM calls a tool with parameters
3. **Observation**: Tool executes, returns result
4. **Loop**: Repeat until final answer

```mermaid
flowchart TD
    A[User Query] --> B[LLM Think]
    B --> C[LLM Decide Tool]
    C --> D[Execute Tool]
    D --> E[Tool Result]
    E --> F{More Steps?}
    F -->|Yes| B
    F -->|No| G[Final Answer]
    
    style A fill:#e1f5ff
    style G fill:#d4edda
    style B fill:#fff3cd
    style D fill:#d6d8d9
```

### When to Use
- Tasks where later steps depend on earlier results
- Sequential workflows (one tool after another)
- Simple tool calling

### When NOT to Use
- Multiple independent tools (use ReWOO)
- Complex state management (use LangGraph)

### Code Example (from `14_react_rewoo.py`)

```python
# ReACT: Sequential execution
def call_model(state):
    response = llm_with_tools.invoke(state["messages"])
    if response.tool_calls:
        return {"messages": [response]}
    return {"messages": [response], "output": response.content}

def should_continue(state):
    if state["messages"][-1].tool_calls:
        return "tools"  # Continue loop
    return END  # Done
```

---

## Pattern 2: ReWOO (Reasoning Without Observation)

**How it works:**
1. **Plan**: LLM generates ALL tool calls upfront
2. **Execute**: Run tools in PARALLEL
3. **Synthesize**: LLM combines results

```mermaid
flowchart TD
    A[User Query] --> B[LLM Plan]
    B --> C[Tool A]
    B --> D[Tool B]
    B --> E[Tool C]
    C --> F[Synthesize Results]
    D --> F
    E --> F
    F --> G[Final Answer]
    
    style A fill:#e1f5ff
    style G fill:#d4edda
    style B fill:#fff3cd
    style C fill:#d6d8d9
    style D fill:#d6d8d9
    style E fill:#d6d8d9
```

### When to Use
- Multiple independent tools (no dependencies)
- Latency-sensitive applications
- When parallelism is beneficial

### When NOT to Use
- When later steps depend on earlier tool results
- When you need adaptive execution

### Performance Comparison (from `14_react_rewoo.py`)

| Pattern | Latency | Speedup |
|---------|---------|---------|
| ReACT | 2.43s | 1× |
| ReWOO | 0.67s | **3.6×** |

### Code Example (from `14_react_rewoo.py`)

```python
# ReWOO: Plan then parallel execute
def plan(state):
    response = llm.invoke(state["messages"])
    # LLM generates: [tool_a(params), tool_b(params), tool_c(params)]
    return {"plan": response.content}

def execute_tool_a(state):
    # Tool A runs in parallel with B and C
    return {"result_a": tool_a(state["plan"]["tool_a_params"])}

def execute_tool_b(state):
    # Tool B runs in parallel with A and C
    return {"result_b": tool_b(state["plan"]["tool_b_params"])}

def synthesize(state):
    # LLM combines results from A, B, C
    response = llm.invoke(f"""
        Plan: {state["plan"]}
        Results: A={state["result_a"]}, B={state["result_b"]}
        Synthesize final answer.
    """)
    return {"output": response.content}
```

---

## Pattern 3: LangGraph State Machines

**How it works:**
- Define **nodes** (functions) and **edges** (transitions)
- Maintain **state** (TypedDict) that flows through nodes
- **Conditional edges** decide next node based on state

```mermaid
flowchart TD
    A[Start] --> B[Triage Node]
    B --> C{Task Type?}
    C -->|root_cause| D[Root Cause Node]
    C -->|remediation| E[Remediation Node]
    C -->|runbook| F[Runbook Node]
    D --> G[End]
    E --> G
    F --> G
    
    style A fill:#e1f5ff
    style G fill:#d4edda
    style B fill:#fff3cd
    style C fill:#fff3cd
    style D fill:#d6d8d9
    style E fill:#d6d8d9
    style F fill:#d6d8d9
```

### When to Use
- Complex workflows with multiple branches
- State persistence (checkpointing)
- Idempotency requirements
- Multi-step processes with loops

### Code Example (from `distributed_agents/orchestrator.py`)

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class IncidentState(TypedDict):
    query: str
    task_type: str  # triage result
    specialist_results: list
    errors: list

def triage_node(state: IncidentState):
    # Classify query, decide which specialist(s) to use
    return {"task_type": "root_cause"}

def root_cause_node(state: IncidentState):
    # Root cause specialist agent
    return {"specialist_results": [{"skill": "root_cause", "result": "..."}]}

# Conditional routing based on task_type
def route_after_triage(state: IncidentState) -> str:
    if state["task_type"] == "root_cause":
        return "root_cause"
    elif state["task_type"] == "remediation":
        return "remediation"
    return END

# Build the graph
builder = StateGraph(IncidentState)
builder.add_node("triage", triage_node)
builder.add_node("root_cause", root_cause_node)
builder.add_conditional_edges("triage", route_after_triage)
graph = builder.compile()
```

---

## Pattern 4: Multi-Agent Systems

**How it works:**
- **Triage agent** classifies queries and routes to specialists
- **Specialist agents** have focused expertise
- **Orchestrator** coordinates agents and merges results

```mermaid
flowchart TD
    A[User Query] --> B[Orchestrator]
    B --> C[Triage Agent]
    C --> D{Intent?}
    D -->|root_cause| E[Root Cause Agent]
    D -->|remediation| F[Remediation Agent]
    D -->|runbook| G[Runbook Agent]
    E --> H[Results Merge]
    F --> H
    G --> H
    H --> I[Final Answer]
    
    style A fill:#e1f5ff
    style I fill:#d4edda
    style C fill:#fff3cd
    style D fill:#fff3cd
    style E fill:#d6d8d9
    style F fill:#d6d8d9
    style G fill:#d6d8d9
```

### Real-World Example (from `a2a_agents/`)

**Agents**:
1. **Triage**: Classifies query intent, routes to specialist
2. **Root Cause**: Finds root causes of incidents
3. **Remediation**: Finds fix steps for incidents
4. **Runbook**: Finds operational procedures

**Communication**:
- **A2A Protocol**: Standardized `SendMessageRequest` / `StreamResponse`
- **AgentCard Discovery**: Each agent exposes `/well-known/agent-card.json`
- **Skill Routing**: Orchestrator routes by skill name

### When to Use
- Multiple domains of expertise
- Parallel processing benefits
- Scalable specialization

### When NOT to Use
- Simple tool calling (use ReACT)
- Single-domain queries (single agent suffices)

---

## Pattern Selection Guide

| Scenario | Pattern | Rationale |
|----------|---------|-----------|
| One tool, sequential | ReACT | Simple, sequential flow |
| Multiple independent tools | ReWOO | Fast parallel execution |
| Complex state machine | LangGraph | State persistence, loops |
| Multiple specialists | Multi-Agent | Specialized expertise |
| Human-in-the-loop | LangGraph | Conditional branches |
| Idempotent operations | LangGraph + Checkpointer | Caching, replay |

---

## Case Study: Incident Intelligence Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                   INCIDENT INTELLIGENCE ARCHITECTURE                │
│                                                                     │
│  User Query                                                         │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────────────────────────────────────────────────────┐      │
│  │                    ORCHESTRATOR                            │      │
│  │  - Accepts query                                         │      │
│  │  - Routes to appropriate specialist(s)                   │      │
│  │  - Merges results, returns final answer                   │      │
│  └──────────────────────────────┬───────────────────────────┘      │
│                                 │                                   │
│          ┌──────────────────────┼──────────────────────┐           │
│          │                      │                      │           │
│          ▼                      ▼                      ▼           │
│  ┌───────────────┐    ┌───────────────┐    ┌───────────────┐      │
│  │  TRIAGE AGENT │    │ ROOT CAUSE    │    │  REMEDIATION  │      │
│  │               │    │  AGENT        │    │   AGENT       │      │
│  │ - Classifies  │    │ - Finds       │    │ - Finds fix   │      │
│  │ - Routes      │    │   root cause  │    │   steps       │      │
│  │               │    │               │    │               │      │
│  │ [A2A Server]  │    │ [A2A Server]  │    │ [A2A Server]  │      │
│  └───────────────┘    └───────────────┘    └───────────────┘      │
│                                                                     │
│  ┌───────────────┐    ┌───────────────┐                           │
│  │  RUNBOOK      │    │   ORCHESTRATOR│                           │
│  │  AGENT        │    │               │                           │
│  │ - Finds       │    │ - Manages     │                           │
│  │   runbooks    │    │   orchestration│                          │
│  │               │    │               │                           │
│  │ [A2A Server]  │    │ [A2A Server]  │                           │
│  └───────────────┘    └───────────────┘                           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**Key Design Decisions**:
1. **Triage first**: Classify query intent before routing
2. **Specialized agents**: Each agent has focused expertise
3. **A2A protocol**: Standardized communication between agents
4. **Parallel fan-out**: Multiple specialists can run in parallel

**How It Works**:
1. User asks: *"What was the root cause of INC-1001?"*
2. Orchestrator → Triage: *"Classify query intent"*
3. Triage → Orchestrator: `"task_type": "root_cause"`
4. Orchestrator → Root Cause Agent: *"Find root cause of INC-1001"*
5. Root Cause Agent → Orchestrator: *"JPA query without index"*
6. Orchestrator → User: Final answer

---

## Next: RAG Architectures → [03_RAG_ARCHITECTURES.md](03_RAG_ARCHITECTURES.md)