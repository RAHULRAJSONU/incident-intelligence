# Section 2: Production Reliability Patterns

## Core Reliability Principles

### 1. Failure is Expected, Not Exceptional
In production, agents will fail. The question isn't *if* but *when* and *how gracefully*.

### 2. Observability First
If you can't observe it, you can't debug it, measure it, or improve it.

### 3. Graceful Degradation
When something fails, the system should degrade gracefully, not crash.

### 4. Defense in Depth
Multiple layers of protection: input validation, retry logic, circuit breakers, fallbacks.

---

## Key Reliability Patterns

### Pattern 1: Retry with Exponential Backoff

**Problem**: Transient failures (API rate limits, network glitches, model timeouts)

**Solution**: Automatic retry with increasing delays between attempts

```
Attempt 1: immediate
Attempt 2: wait 1s
Attempt 3: wait 2s
Attempt 4: wait 4s
Attempt 5: wait 8s
Give up
```

**Implementation Considerations**:
- Max retry limit (typically 3-5 attempts)
- Jitter to prevent thundering herd
- Backoff multiplier (usually 2x)
- Error filtering (only retry certain errors)

---

### Pattern 2: Circuit Breaker

**Problem**: When a service is down, continuously retrying wastes resources and delays recovery

**Solution**: Trip a "circuit" when failures exceed threshold, stop calling the service temporarily

```
State: CLOSED (normal operation)
When failures > threshold: transition to OPEN
State: OPEN (circuit tripped) - reject all requests immediately
After timeout: transition to HALF_OPEN (test with one request)
State: CLOSED (if successful) or OPEN (if failed)
```

**Implementation Considerations**:
- Failure threshold (typically 5 consecutive failures)
- Recovery timeout (typically 30s-5min)
- Half-open test strategy
- Logging when circuit trips

---

### Pattern 3: Timeout with Fallback

**Problem**: Slow responses block the entire system, cause cascading failures

**Solution**: Set hard timeouts, provide fallback behavior when timeout occurs

**Timeout Types**:
- Connection timeout: Cannot establish connection (typically 5-10s)
- Read timeout: Cannot read response (typically 30-60s)
- Total timeout: Maximum total request time (typically 2-5min)

**Fallback Strategies**:
- Return cached data
- Return partial results
- Return default/fallback response
- Queue for later processing
- Use simpler model

---

### Pattern 4: Rate Limiting & Throttling

**Problem**: API rate limits, model token limits, resource exhaustion

**Solution**: Control request rate to stay within limits

**Strategies**:
- Token bucket algorithm (constant rate with burst capacity)
- Leaky bucket algorithm (smooth rate control)
- Adaptive rate limiting based on response codes

**Implementation Considerations**:
- Per-model rate limits
- Per-user rate limits
- Global rate limits
- Priority queues for critical requests

---

### Pattern 5: Circuit Reset with Retry

**Problem**: When a system fails and recovers, immediately resuming full load can cause re-failure

**Solution**: Gradually increase load after failure

```
1. Circuit opens after failures
2. Wait for recovery timeout
3. Circuit half-opens, allow 1 test request
4. If success, gradually increase allowed requests
5. Return to normal after successful ramp-up
```

---

### Pattern 6: Input Validation & Sanitization

**Problem**: Malformed inputs cause agent confusion or security issues

**Solution**: Validate inputs before processing

**Validation Types**:
- Length limits (input/output token limits)
- Format validation (JSON schema, email format)
- Content filtering (hate speech, toxic content)
- Context size limits (context window overflow prevention)

---

### Pattern 7: Context Pruning & Summarization

**Problem**: Context windows overflow, causing token waste and performance issues

**Solution**: Dynamically manage context size

**Strategies**:
- Last-in-first-out (discard oldest messages)
- Summary windows (compress history into summaries)
- Relevance scoring (keep most relevant context)
- Token-based pruning (track token count, prune when threshold reached)

---

### Pattern 8: Graceful Degradation

**Problem**: When a tool or service fails, the entire agent stops

**Solution**: Provide alternative paths when components fail

**Strategies**:
- Try alternate tools first
- Fall back to simpler methods
- Return partial results
- Queue for later retry
- Alert and continue with manual override

---

## Common Agent Failure Modes

### 1. Infinite Loops
**Symptoms**: Agent continues generating tokens indefinitely
**Remediation**: 
- Maximum step/iteration limits
- Loop detection (detect repeated patterns)
- Token budget enforcement

### 2. Tool Call Failures
**Symptoms**: Tool calls fail, agent doesn't recover
**Remediation**:
- Retry with exponential backoff
- Fallback tools
- Human-in-the-loop escalation

### 3. Hallucination
**Symptoms**: Agent generates false information confidently
**Remediation**:
- Confidence thresholds
- Source citation requirements
- Fact verification steps
- Tool-assisted verification

### 4. Context Overflow
**Symptoms**: Model returns context length errors
**Remediation**:
- Dynamic context pruning
- Message summarization
- Token budget enforcement

### 5. Tool Execution Errors
**Symptoms**: Tools fail with runtime errors
**Remediation**:
- Error categorization (transient vs permanent)
- Appropriate retry logic
- Fallback execution paths
- Detailed error reporting

---

## Monitoring & Observability

### Key Metrics to Track
1. **Success Rate**: Percentage of successful agent runs
2. **Latency**: Time per step, total time per run
3. **Token Usage**: Tokens per step, total tokens (cost)
4. **Retry Rate**: Percentage of operations needing retries
5. **Failure Rate by Type**: Categorize failures for targeted fixes
6. **Circuit Breaker Status**: When and how often circuits trip

### Logging Best Practices
1. **Structured Logging**: JSON format for easy parsing
2. **Trace IDs**: Correlate all logs for a single agent run
3. **Step-Level Logging**: Log each agent step with context
4. **Error Context**: Include full error details, stack traces
5. **Performance Metrics**: Log timing for each operation

---

## Next Steps

Go to `03-production-failures.md` to learn from real-world case studies.

Or try the practical examples in the `examples/` directory to build hands-on experience.