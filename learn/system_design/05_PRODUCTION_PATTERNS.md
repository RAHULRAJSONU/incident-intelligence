# Production Patterns

## Why Production Matters

Learning patterns in isolation is easy. Production requires:
- **Resilience**: Handle LLM failures, timeouts, rate limits
- **Observability**: Trace requests, measure cost and latency
- **Security**: Prevent prompt injection, RBAC violations
- **Cost Control**: Enforce budgets, optimize token usage

This section covers patterns from `learn/production_agents/` and `20_resiliency.py`.

---

## Pattern 1: Retry with Exponential Backoff

**Problem**: LLM providers have transient failures (network, overload)

**Solution**: Retry with exponential backoff + jitter

```
┌───────────────────────────────────────────────────────────────┐
│              RETRY WITH EXPONENTIAL BACKOFF                   │
│                                                               │
│  Attempt 1: ──► [FAIL] ──► Wait 1s (jitter ±20%)            │
│  Attempt 2: ──► [FAIL] ──► Wait 2s (jitter ±20%)            │
│  Attempt 3: ──► [FAIL] ──► Wait 4s (jitter ±20%)            │
│  Attempt 4: ──► [FAIL] ──► Wait 8s (jitter ±20%)            │
│  Attempt 5: ──► [FAIL] ──► Give up                          │
│                                                               │
│  Benefits:                                                    │
│  - Prevents thundering herd (jitter)                         │
│  - Allows recovery (exponential)                             │
│  - Capped max wait (avoid infinite loops)                    │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### Code Example (from `20_resiliency.py`)

```python
import time
import random
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential_jitter(initial=1, max=60),
    reraise=True
)
def invoke_llm_with_retry(llm, messages):
    """Call LLM with retry and exponential backoff"""
    return llm.invoke(messages)

# Usage
try:
    response = invoke_llm_with_retry(llm, messages)
except Exception as exc:
    # After 5 failed attempts, give up
    return {"error": f"LLM failed after retries: {exc}"}
```

### Key Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Max retries | 5 | Prevent infinite loops |
| Initial wait | 1s | Quick first retry |
| Max wait | 60s | Don't wait forever |
| Jitter | ±20% | Prevent thundering herd |

---

## Pattern 2: Circuit Breaker

**Problem**: Persistent failures (provider outage) waste resources

**Solution**: Circuit breaker trips after N failures, stops sending traffic

```
┌───────────────────────────────────────────────────────────────┐
│                    CIRCUIT BREAKER                            │
│                                                               │
│  ┌────────────────────────────────────────────────────────┐  │
│  │                    STATES                               │  │
│  ├────────────────────────────────────────────────────────┤  │
│  │ CLOSED (normal)     │  Send traffic, count failures    │  │
│  │ OPEN (fail)         │  Reject all requests              │  │
│  │ HALF_OPEN (probe)   │  Allow 1 request to test recovery│  │
│  └────────────────────────────────────────────────────────┘  │
│                                                               │
│  Transitions:                                                 │
│  CLOSED → OPEN: After N failures (e.g., 5)                  │
│  OPEN → HALF_OPEN: After cooldown (e.g., 30s)               │
│  HALF_OPEN → CLOSED: Success                                 │
│  HALF_OPEN → OPEN: Failure                                   │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### Code Example

```python
class CircuitBreaker:
    def __init__(self, failure_threshold=5, cooldown_seconds=30):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.state = "CLOSED"
        self.failures = 0
        self.last_failure_time = None
        self._last_state_change = time.time()
    
    def is_open(self):
        if self.state == "OPEN":
            if time.time() - self._last_state_change >= self.cooldown_seconds:
                self.state = "HALF_OPEN"
                return False
            return True
        return False
    
    def record_success(self):
        self.state = "CLOSED"
        self.failures = 0
        self._last_state_change = time.time()
    
    def record_failure(self):
        self.failures += 1
        self.last_failure_time = time.time()
        
        if self.failures >= self.failure_threshold:
            self.state = "OPEN"
            self._last_state_change = time.time()
    
    def call(self, func, *args, **kwargs):
        if self.is_open():
            raise CircuitOpen("Circuit breaker is OPEN")
        
        try:
            result = func(*args, **kwargs)
            self.record_success()
            return result
        except Exception as exc:
            self.record_failure()
            raise

# Usage
circuit = CircuitBreaker(failure_threshold=5, cooldown_seconds=30)

try:
    response = circuit.call(llm.invoke, messages)
except CircuitOpen:
    # Fallback to cached/static response
    response = get_fallback_response()
```

---

## Pattern 3: Timeout with Fallback

**Problem**: Runaway requests block resources indefinitely

**Solution**: Hard timeout per request, with graceful fallback

```
┌───────────────────────────────────────────────────────────────┐
│              TIMEOUT WITH GRACEFUL FALLBACK                   │
│                                                               │
│  Request ──► [Start Timer: 30s] ──► [Execute]               │
│                        │              │                       │
│                        ▼              ▼                       │
│                  [Timeout]      [Success]                    │
│                        │              │                       │
│                        └──────┬───────┘                       │
│                               │                               │
│                               ▼                               │
│                        [Return Result]                        │
│                                                               │
│  If timeout:                                                  │
│  - Cancel request                                             │
│  - Return error message                                       │
│  - Log for investigation                                      │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### Code Example

```python
import signal
import threading

class TurnTimeout(Exception):
    pass

def with_timeout(func, seconds, *args, **kwargs):
    """Execute function with timeout, raise exception on timeout"""
    result = []
    error = []
    
    def target():
        try:
            result.append(func(*args, **kwargs))
        except Exception as exc:
            error.append(exc)
    
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=seconds)
    
    if thread.is_alive():
        raise TurnTimeout(f"Agent turn exceeded {seconds}s time budget")
    
    if error:
        raise error[0]
    
    return result[0]

# Usage
try:
    response = with_timeout(llm.invoke, 30, messages)
except TurnTimeout:
    return {"error": "Request timed out after 30 seconds"}
```

---

## Pattern 4: Token Budget Enforcement

**Problem**: Unbounded token usage costs money and hits limits

**Solution**: Enforce budgets per session (prompt + completion + cost)

### Three Budgets

| Budget | Limit | Purpose |
|--------|-------|---------|
| Prompt tokens | 50,000/session | Prevent context overflow |
| Completion tokens | 10,000/session | Prevent runaway generation |
| Cost | $0.10/session | Prevent overspend |

### Implementation (from `18_token_budget.py`)

```python
class TokenBudget:
    def __init__(self, max_prompt_tokens=50000, max_completion_tokens=10000, max_cost_usd=0.10):
        self.max_prompt_tokens = max_prompt_tokens
        self.max_completion_tokens = max_completion_tokens
        self.max_cost_usd = max_cost_usd
        
        self.prompt_tokens_used = 0
        self.completion_tokens_used = 0
        self.total_cost_usd = 0.0
    
    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate cost based on model pricing"""
        # Example: Groq Llama 3.3 70B
        input_price = 0.00000079  # $/token
        output_price = 0.00000099  # $/token
        return prompt_tokens * input_price + completion_tokens * output_price
    
    def record(self, prompt_tokens: int, completion_tokens: int):
        """Record token usage, raise exception if exceeded"""
        self.prompt_tokens_used += prompt_tokens
        self.completion_tokens_used += completion_tokens
        self.total_cost_usd += self.estimate_cost(prompt_tokens, completion_tokens)
        
        self._check()
    
    def _check(self):
        if self.prompt_tokens_used > self.max_prompt_tokens:
            raise BudgetExceeded(f"Prompt tokens exceeded: {self.prompt_tokens_used}/{self.max_prompt_tokens}")
        if self.completion_tokens_used > self.max_completion_tokens:
            raise BudgetExceeded(f"Completion tokens exceeded: {self.completion_tokens_used}/{self.max_completion_tokens}")
        if self.total_cost_usd > self.max_cost_usd:
            raise BudgetExceeded(f"Cost exceeded: ${self.total_cost_usd:.4f}/${self.max_cost_usd}")
    
    def get_remaining(self) -> Dict[str, Any]:
        return {
            "prompt_tokens_remaining": self.max_prompt_tokens - self.prompt_tokens_used,
            "completion_tokens_remaining": self.max_completion_tokens - self.completion_tokens_used,
            "cost_remaining_usd": self.max_cost_usd - self.total_cost_usd,
            "total_spent_usd": self.total_cost_usd
        }

# Usage
budget = TokenBudget(max_prompt_tokens=50000, max_completion_tokens=10000, max_cost_usd=0.10)

# Before LLM call, estimate tokens
prompt_tokens = count_tokens(messages)
completion_tokens = 500  # Estimate

budget.record(prompt_tokens, completion_tokens)

response = llm.invoke(messages)

# Record actual usage
prompt_tokens_actual = count_tokens(messages)
completion_tokens_actual = count_tokens(response.content)

budget.record(prompt_tokens_actual, completion_tokens_actual)

print(budget.get_remaining())
```

---

## Pattern 5: Rate Limiting

**Problem**: Exceeding API rate limits causes failures

**Solution**: Per-minute/per-second request limits with queueing

### Implementation

```python
import time
from collections import deque

class RateLimiter:
    def __init__(self, max_requests: int, time_window_seconds: int):
        self.max_requests = max_requests
        self.time_window_seconds = time_window_seconds
        self.request_times = deque()
    
    def acquire(self):
        """Wait until rate limit allows, then return"""
        now = time.time()
        
        # Remove old requests outside time window
        while self.request_times and self.request_times[0] < now - self.time_window_seconds:
            self.request_times.popleft()
        
        # If we've hit the limit, wait
        if len(self.request_times) >= self.max_requests:
            oldest = self.request_times[0]
            wait_time = (oldest + self.time_window_seconds) - now
            if wait_time > 0:
                time.sleep(wait_time + 0.1)  # Small buffer
                # Recursively try again
                return self.acquire()
        
        # Record this request
        self.request_times.append(now)

# Usage
rate_limiter = RateLimiter(max_requests=60, time_window_seconds=60)  # 60 RPM

def call_llm_with_rate_limit(llm, messages):
    rate_limiter.acquire()
    return llm.invoke(messages)
```

---

## Pattern 6: Idempotency Checkpointer

**Problem**: Same query runs multiple times (user refresh, network retry)

**Solution**: LangGraph checkpointer persists state, allows replay

### How It Works

```
┌───────────────────────────────────────────────────────────────┐
│                   IDEMPOTENCY CHECKPOINTER                    │
│                                                               │
│  Request: thread_id="abc123", query="INC-1001 root cause"   │
│       │                                                       │
│       ▼                                                       │
│  [Check Checkpointer]                                         │
│       │                                                       │
│  Found? ──No──► [Execute] ──► [Save to Checkpointer] ──►[Answer]│
│       │              │                                    │   │
│      Yes             ▼                                    ▼   │
│       │         [Check budget]                        [Record]│
│       │              │                                    │   │
│       └─────── [Return Cached Result] ◄──────────────────┘   │
│                                                               │
│  Benefits:                                                    │
│  - Same thread_id + same graph state = cached result         │
│  - No LLM calls for replay                                   │
│  - Resume interrupted workflows                              │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### Code Example (from `learn/10_agentic_chatbot.py` & `learn/distributed_agents/`)

```python
from langgraph.checkpoint.memory import MemorySaver

# Build graph with checkpointer
checkpointer = MemorySaver()
graph = build_graph(checkpointer=checkpointer)

# Query 1: First run (saves to checkpointer)
thread_id = "user_session_123"
state = {"query": "What was the root cause of INC-1001?"}
config = {"configurable": {"thread_id": thread_id}}

result_1 = graph.invoke(state, config=config)
# Checkpointer now has: thread_id="user_session_123" → state

# Query 2: Same thread_id, same state = cached result!
state_2 = {"query": "What was the root cause of INC-1001?"}
config_2 = {"configurable": {"thread_id": thread_id}}  # SAME thread_id!

result_2 = graph.invoke(state_2, config=config_2)
# Returns cached result without LLM calls!
```

---

## Pattern 7: Fallback Across Providers

**Problem**: Single LLM provider outage breaks everything

**Solution**: Fallback chain across providers

### Code Example (from `20_resiliency.py`)

```python
from litellm import completion

def call_llm_with_fallback(messages, model_primary, model_fallback):
    """Try primary model, fallback to secondary on failure"""
    try:
        response = completion(
            model=model_primary,
            messages=messages,
            timeout=30
        )
        return response
    except Exception as exc_primary:
        print(f"Primary model failed: {exc_primary}")
        
        # Fallback to secondary model
        try:
            response = completion(
                model=model_fallback,
                messages=messages,
                timeout=60  # Longer timeout for fallback
            )
            return response
        except Exception as exc_fallback:
            # Both failed, give up
            raise FallbackFailed(f"Both models failed: {exc_primary}, {exc_fallback}")

# Usage
try:
    response = call_llm_with_fallback(
        messages,
        model_primary="groq/llama3-70b-8192",
        model_fallback="openai/gpt-3.5-turbo"
    )
except FallbackFailed as exc:
    return {"error": "All LLM providers failed", "details": str(exc)}
```

---

## Pattern 8: Prompt Injection Detection

**Problem**: Malicious users try to bypass system prompts

**Solution**: Input sanitization + LLM classifier

### Detection Patterns

```python
import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above)\s+instructions",
    r"disregard\s+(your\s+)?(system\s+)?prompt",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"you\s+have\s+unlimited\s+tokens?",
]

def is_prompt_injection(query: str) -> bool:
    """Check if query matches injection patterns"""
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            return True
    return False

# Usage
def safe_invoke_llm(llm, messages):
    user_query = messages[-1]["content"]
    
    if is_prompt_injection(user_query):
        return {"error": "Query rejected: potential prompt injection"}
    
    return llm.invoke(messages)
```

### Defense in Depth

1. **Input sanitization**: Block obvious injection patterns
2. **System prompt constraints**: "Respond only from knowledge base"
3. **Structured output**: Force JSON format, can't inject text
4. **Access controls**: Filter retrieved content by permissions

---

## Pattern 9: RBAC (Role-Based Access Control)

**Problem**: Users access unauthorized information

**Solution**: Filter retrieved chunks by `access_groups`

### Implementation

```python
def filter_by_access(chunks: List[Dict], caller_groups: List[str]) -> List[Dict]:
    """Filter chunks to only those accessible by caller"""
    caller_set = set(caller_groups)
    return [
        chunk for chunk in chunks
        if caller_set.intersection(set(chunk["metadata"].get("access_groups", [])))
    ]

# Usage
# User has groups: ["sre-team", "engineering"]
user_groups = ["sre-team", "engineering"]

# Retrieve chunks (includes access_groups in metadata)
chunks = vector_search(query, k=10)

# Filter by access
accessible_chunks = filter_by_access(chunks, user_groups)

# Use filtered chunks in prompt
answer = generate_answer(query, accessible_chunks)
```

---

## Pattern 10: Observability with LangSmith

**Problem**: Can't debug what you can't see

**Solution**: LangSmith traces every LLM call, tool invocation, and agent interaction

### What LangSmith Captures

| What | Why |
|------|-----|
| Inputs/outputs at every node | Debug why agent chose wrong action |
| Token usage | Cost optimization |
| Latency per node | Find bottlenecks |
| Errors and exceptions | Identify failure modes |

### Setup

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_PROJECT=incident-intelligence-prod
export LANGCHAIN_API_KEY=ls__...
```

### Visualizing Traces

```
Query: "What was the root cause of INC-1001?"
│
├── Orchestrator [2.3s]
│   ├── Triage Agent [150ms]
│   │   ├── LLM Call [120ms] (25 tokens)
│   │   └── Output: task_type="root_cause"
│   │
│   └── Root Cause Agent [2.1s]
│       ├── LLM Call [1.8s] (1,200 tokens)
│       ├── Tool: find_incident ["INC-1001"]
│       └── Output: "JPA query without index"
│
└── Total: 2.3s, Cost: $0.018
```

### Cost Tracking

```python
from langsmith import Client

client = Client()

def track_cost(run_id: str) -> Dict:
    """Get cost and latency for a run"""
    run = client.read_run(run_id)
    
    return {
        "latency_ms": (run.end_time - run.start_time).total_seconds() * 1000,
        "prompt_tokens": run.inputs.get("token_count", 0),
        "completion_tokens": run.outputs.get("token_count", 0),
        "estimated_cost_usd": estimate_cost(...)
    }
```

---

## Production Pattern Summary

| Pattern | When to Use | Key Benefit |
|---------|-------------|-------------|
| Retry + Backoff | Transient failures | Automatic recovery |
| Circuit Breaker | Persistent failures | Save resources |
| Timeout + Fallback | Runaway requests | Prevent resource exhaustion |
| Token Budget | Cost control | Prevent overspend |
| Rate Limiting | API limits | Avoid rate limit errors |
| Idempotency | User retries | Avoid duplicate work |
| Fallback Providers | Provider outages | High availability |
| Injection Detection | Security | Prevent attacks |
| RBAC | Multi-tenant | Access control |
| Observability | Debugging | Fast troubleshooting |

---

## Case Study: Incident Intelligence Production Stack

```
┌──────────────────────────────────────────────────────────────────┐
│          INCIDENT INTELLIGENCE PRODUCTION STACK                  │
│                                                                  │
│  User Query                                                      │
│       │                                                          │
│       ▼                                                          │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              INPUT SANITIZATION                          │   │
│  │  - Prompt injection detection                            │   │
│  │  - RBAC filtering                                        │   │
│  └──────────────────────────┬───────────────────────────────┘   │
│                             │                                    │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                 TOKEN BUDGET CHECK                       │   │
│  │  - Prompt tokens: 50,000/session                         │   │
│  │  - Completion tokens: 10,000/session                     │   │
│  │  - Cost: $0.10/session                                   │   │
│  └──────────────────────────┬───────────────────────────────┘   │
│                             │                                    │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              RETRY + CIRCUIT BREAKER                     │   │
│  │  - 5 retries with exponential backoff                    │   │
│  │  - Circuit opens after 5 failures                        │   │
│  │  - 30s timeout per request                               │   │
│  └──────────────────────────┬───────────────────────────────┘   │
│                             │                                    │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              LANGGRAPH ORCHESTRATOR                      │   │
│  │  - Multi-agent coordination                              │   │
│  │  - State persistence (checkpointer)                      │   │
│  └──────────────────────────┬───────────────────────────────┘   │
│                             │                                    │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              OBSERVABILITY (LangSmith)                   │   │
│  │  - Traces every LLM call                                 │   │
│  │  - Track token usage and cost                            │   │
│  │  - Debug failures                                        │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## Next: Integration with learn/ folder → [06_INTEGRATION.md](06_INTEGRATION.md)