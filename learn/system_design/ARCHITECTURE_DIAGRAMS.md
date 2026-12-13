# Architecture Diagrams (Mermaid)

## Agent Architectures

### ReACT Pattern (Sequential Tool Use)

```mermaid
flowchart TD
    A[User Query] --> B[LLM: Analyze Query]
    B --> C[LLM: Decide Tool]
    C --> D[Execute Tool]
    D --> E[Tool Result]
    E --> F{More Steps?}
    F -->|Yes| B
    F -->|No| G[Final Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style G fill:#d4edda,stroke:#333
    style B fill:#fff3cd,stroke:#333
    style D fill:#d6d8d9,stroke:#333
```

### ReWOO Pattern (Parallel Tool Execution)

```mermaid
flowchart TD
    A[User Query] --> B[LLM: Generate Plan]
    B --> C[Tool A]
    B --> D[Tool B]
    B --> E[Tool C]
    C --> F[LLM: Synthesize Results]
    D --> F
    E --> F
    F --> G[Final Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style G fill:#d4edda,stroke:#333
    style B fill:#fff3cd,stroke:#333
    style C fill:#d6d8d9,stroke:#333
    style D fill:#d6d8d9,stroke:#333
    style E fill:#d6d8d9,stroke:#333
```

### LangGraph Multi-Agent

```mermaid
flowchart TD
    A[Start] --> B[Triage Node]
    B --> C{Task Type?}
    C -->|root_cause| D[Root Cause Agent]
    C -->|remediation| E[Remediation Agent]
    C -->|runbook| F[Runbook Agent]
    D --> G[End]
    E --> G
    F --> G
    
    style A fill:#e1f5ff,stroke:#333
    style G fill:#d4edda,stroke:#333
    style B fill:#fff3cd,stroke:#333
    style C fill:#fff3cd,stroke:#333
    style D fill:#d6d8d9,stroke:#333
    style E fill:#d6d8d9,stroke:#333
    style F fill:#d6d8d9,stroke:#333
```

## RAG Architectures

### Naive RAG (Baseline)

```mermaid
flowchart TD
    A[User Query] --> B[Vector Store]
    B --> C[Retrieve Top-K]
    C --> D[LLM Prompt]
    D --> E[Generate Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style E fill:#d4edda,stroke:#333
    style B fill:#d6d8d9,stroke:#333
```

### Corrective RAG (CRAG)

```mermaid
flowchart TD
    A[User Query] --> B[Vector Store]
    B --> C[Retrieve Top-K]
    C --> D[Grade Relevance]
    D --> E{Quality Good?}
    E -->|Yes| F[Generate Answer]
    E -->|No| G[Fallback KB/Web]
    G --> F
    F --> H[Final Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style H fill:#d4edda,stroke:#333
    style D fill:#fff3cd,stroke:#333
    style E fill:#fff3cd,stroke:#333
```

### Graph RAG (Knowledge Graph)

```mermaid
flowchart TD
    A[User Query] --> B[Extract Entities]
    B --> C[Graph Traversal]
    C --> D[Find Related Entities]
    D --> E[LLM: Generate from Path]
    E --> F[Final Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style F fill:#d4edda,stroke:#333
    style C fill:#d6d8d9,stroke:#333
```

### Agentic RAG (LLM-Controlled Search)

```mermaid
flowchart TD
    A[User Query] --> B[LLM: Plan Search]
    B --> C[Execute Search]
    C --> D[Assess Sufficiency]
    D --> E{Sufficient?}
    E -->|No| F[LLM: Refine Query]
    F --> C
    E -->|Yes| G[LLM: Generate Answer]
    G --> H[Final Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style H fill:#d4edda,stroke:#333
    style B fill:#fff3cd,stroke:#333
    style D fill:#fff3cd,stroke:#333
    style E fill:#fff3cd,stroke:#333
```

## Memory Architecture

### 5-Tier Memory Hierarchy

```mermaid
flowchart TB
    subgraph LLM["LLM Context Window"]
        A1[Working Memory]
        A2[Current Conversation]
        A3[Tool Results]
    end
    
    subgraph Short_Term["Short-Term Memory"]
        B1[Session Memory<br/>Redis<br/>24h TTL]
        B2[Procedural Memory<br/>Redis<br/>1h TTL]
    end
    
    subgraph Long_Term["Long-Term Memory"]
        C1[Semantic Memory<br/>pgvector<br/>Persistent]
        C2[Episodic Memory<br/>PostgreSQL<br/>Persistent]
        C3[Long-Term Analytics<br/>PostgreSQL<br/>Persistent]
    end
    
    A1 --> B1
    A2 --> B1
    A3 --> B1
    B1 --> C1
    B2 --> C3
    C1 --> C2
    C2 --> C3
    
    style LLM fill:#f8f9fa,stroke:#333
    style Short_Term fill:#e7f3ff,stroke:#333
    style Long_Term fill:#d4edda,stroke:#333
```

## Production Patterns

### Retry with Exponential Backoff

```mermaid
flowchart TD
    A[Request] --> B[Attempt 1]
    B --> C{Success?}
    C -->|Yes| D[Return Result]
    C -->|No| E[Wait 1s + Jitter]
    E --> F[Attempt 2]
    F --> G{Success?}
    G -->|Yes| D
    G -->|No| H[Wait 2s + Jitter]
    H --> I[Attempt 3]
    I --> J{Success?}
    J -->|Yes| D
    J -->|No| K[Wait 4s + Jitter]
    K --> L[Attempt 4]
    L --> M{Success?}
    M -->|Yes| D
    M -->|No| N[Wait 8s + Jitter]
    N --> O[Attempt 5]
    O --> P{Success?}
    P -->|Yes| D
    P -->|No| Q[Give Up]
    
    style A fill:#e1f5ff,stroke:#333
    style D fill:#d4edda,stroke:#333
    style Q fill:#f8d7da,stroke:#333
    style C fill:#fff3cd,stroke:#333
    style G fill:#fff3cd,stroke:#333
    style J fill:#fff3cd,stroke:#333
    style M fill:#fff3cd,stroke:#333
    style P fill:#fff3cd,stroke:#333
```

### Circuit Breaker States

```mermaid
flowchart TD
    A[CLOSED<br/>Normal] --> B{Failures >= 5?}
    B -->|Yes| C[OPEN<br/>Reject All]
    B -->|No| D[Send Request]
    D --> E{Success?}
    E -->|Yes| A
    E -->|No| F{Failures >= 5?}
    F -->|Yes| C
    F -->|No| A
    
    C --> G{Cooldown Passed?}
    G -->|Yes| H[HALF_OPEN<br/>Probe]
    G -->|No| C
    H --> I{Success?}
    I -->|Yes| A
    I -->|No| C
    
    style A fill:#d4edda,stroke:#333
    style C fill:#f8d7da,stroke:#333
    style H fill:#fff3cd,stroke:#333
    style B fill:#fff3cd,stroke:#333
    style G fill:#fff3cd,stroke:#333
    style E fill:#fff3cd,stroke:#333
    style F fill:#fff3cd,stroke:#333
    style I fill:#fff3cd,stroke:#333
```

### Idempotency via Checkpointer

```mermaid
flowchart TD
    A[Request: thread_id] --> B{In Checkpointer?}
    B -->|Yes| C[Return Cached Result]
    B -->|No| D[Execute Request]
    D --> E[Save to Checkpointer]
    E --> F[Return Result]
    
    style A fill:#e1f5ff,stroke:#333
    style C fill:#d4edda,stroke:#333
    style F fill:#d4edda,stroke:#333
    style B fill:#fff3cd,stroke:#333
```

## Hybrid RAG Architecture

### Intent Classification & Multi-Method Retrieval

```mermaid
flowchart TD
    A[User Query] --> B[Intent Classifier]
    B --> C{Intent Type?}
    C -->|natural_language| D[Vector Search]
    C -->|structured| E[KG Traversal]
    C -->|hybrid| F[Both Methods]
    D --> G[Hybrid Synthesizer]
    E --> G
    F --> G
    G --> H[LLM Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style H fill:#d4edda,stroke:#333
    style B fill:#fff3cd,stroke:#333
    style C fill:#fff3cd,stroke:#333
    style D fill:#d6d8d9,stroke:#333
    style E fill:#d6d8d9,stroke:#333
```

## Full System Architecture

### Multi-Agent Incident Intelligence System

```mermaid
flowchart TD
    A[User Query] --> B[Orchestrator]
    B --> C[Triage Agent]
    C --> D{Task Type}
    D -->|root_cause| E[Root Cause Agent]
    D -->|remediation| F[Remediation Agent]
    D -->|runbook| G[Runbook Agent]
    
    E --> H[Results Merge]
    F --> H
    G --> H
    H --> I[Final Answer]
    
    style A fill:#e1f5ff,stroke:#333
    style I fill:#d4edda,stroke:#333
    style C fill:#fff3cd,stroke:#333
    style D fill:#fff3cd,stroke:#333
    style E fill:#d6d8d9,stroke:#333
    style F fill:#d6d8d9,stroke:#333
    style G fill:#d6d8d9,stroke:#333
```

### Production Stack with All Components

```mermaid
flowchart TB
    subgraph INPUT["Input Layer"]
        A1[User Query]
        A2[Input Sanitization]
        A3[RBAC Check]
    end
    
    subgraph BUDGET["Budget Layer"]
        B1[Token Budget Check]
        B2[Cost Budget Check]
    end
    
    subgraph RESILIENCE["Resilience Layer"]
        C1[Retry + Backoff]
        C2[Circuit Breaker]
        C3[Timeout Guard]
    end
    
    subgraph ORCHESTRATION["Orchestration Layer"]
        D1[LangGraph Graph]
        D2[Agent Coordination]
        D3[Checkpointer]
    end
    
    subgraph OBSERVABILITY["Observability Layer"]
        E1[LangSmith Tracing]
        E2[Metrics Tracking]
        E3[Cost Monitoring]
    end
    
    A1 --> A2 --> B1 --> C1 --> D1 --> E1
    A2 --> B2
    C1 --> C2 --> C3 --> D1
    D1 --> D2 --> D3 --> E2
    D3 --> E3
    
    style INPUT fill:#e1f5ff,stroke:#333
    style BUDGET fill:#d6d8d9,stroke:#333
    style RESILIENCE fill:#fff3cd,stroke:#333
    style ORCHESTRATION fill:#d4edda,stroke:#333
    style OBSERVABILITY fill:#e2e3e5,stroke:#333
```

## Production Pattern Selection Matrix

```mermaid
flowchart TD
    A[Need Pattern?] --> B{Problem Type?}
    
    B -->|Transient Failures| C[Retry + Backoff]
    B -->|Persistent Failures| D[Circuit Breaker]
    B -->|Runaway Requests| E[Timeout + Fallback]
    B -->|Cost Control| F[Token Budget]
    B -->|API Limits| G[Rate Limiting]
    B -->|User Retries| H[Idempotency]
    B -->|Provider Outage| I[Fallback Providers]
    B -->|Security| J[Injection Detection]
    B -->|Multi-Tenant| K[RBAC]
    B -->|Debugging| L[Observability]
    
    style A fill:#e1f5ff,stroke:#333
    style C fill:#d4edda,stroke:#333
    style D fill:#d4edda,stroke:#333
    style E fill:#d4edda,stroke:#333
    style F fill:#d4edda,stroke:#333
    style G fill:#d4edda,stroke:#333
    style H fill:#d4edda,stroke:#333
    style I fill:#d4edda,stroke:#333
    style J fill:#d4edda,stroke:#333
    style K fill:#d4edda,stroke:#333
    style L fill:#d4edda,stroke:#333
```