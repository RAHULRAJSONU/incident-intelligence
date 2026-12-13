# Section 4: Observability for Agents

## Why Observability Matters

Observability is the ability to understand a system's internal state by examining its outputs. For production agents, it's critical because:

- **Debugging**: Agents make complex decisions that are hard to trace
- **Performance**: Token usage, latency, and throughput metrics are essential
- **Reliability**: Monitoring success/failure rates helps catch issues early
- **Cost**: LLM usage is charged per token; monitoring prevents budget overruns

## Key Observability Pillars

### 1. Logging

**Structured logging** with trace IDs enables:
- Correlating all events for a single agent run
- Debugging multi-step workflows
- Identifying failure points

**Best practices:**
- Use JSON format for easy parsing
- Include trace_id, agent_id, timestamp
- Log at appropriate levels (DEBUG, INFO, WARNING, ERROR)
- Log both entry and exit of key functions

### 2. Metrics

**Key metrics to track:**
- **Requests**: Total requests, success rate, failure rate
- **Latency**: P50, P95, P99 response times
- **Tokens**: Context tokens, generated tokens, total cost
- **Tools**: Tool call success/failure rates
- **Memory**: Peak memory usage, memory per request

**Metric types:**
- **Counters**: Incremental counts (total requests, errors)
- **Histograms**: Value distributions (latency, token counts)
- **Gauges**: Current values (memory usage, queue length)

### 3. Tracing

**Distributed tracing** shows the flow of requests through the system:
- Each request gets a unique trace_id
- Spans represent individual operations
- Timing information shows where time is spent

**Agent-specific tracing:**
- Trace agent execution steps
- Trace tool calls
- Trace context pruning decisions
- Trace rate limiting decisions

### 4. Alerts

**Alerting thresholds:**
- Failure rate > 5% (critical)
- Latency P99 > 10s (warning)
- Token budget usage > 80% (warning)
- Circuit breaker trips (critical)

**Alert channels:**
- Slack/email for critical alerts
- Monitoring dashboard for warnings
- Automated remediation for recoverable issues

## Observability Tools

### Open Source
- **Prometheus**: Metrics collection and querying
- **Grafana**: Metrics visualization
- **Jaeger**: Distributed tracing
- **Elasticsearch + Kibana**: Log aggregation and search

### Agent-Specific
- **LangSmith**: Agent tracing, evaluation, debugging
- **Traceloop**: Agent observability and monitoring
- **Arize**: ML/AI model monitoring

## Implementation Example

```python
# Logging with trace ID
trace_id = str(uuid.uuid4())[:8]
logger.info("Processing request", {"trace_id": trace_id, "user_message": msg})

# Metrics collection
metrics.increment("requests.processed")
metrics.record("request_duration", duration_ms)

# Tracing
tracer = Tracer(agent_id="agent1")
trace_id = tracer.start_trace("agent_run")
span = tracer.start_span("process_message", trace_id)
# ... do work ...
tracer.end_span(span)
```

## Cost Observability

**Track token usage per operation:**
- Context window tokens
- Input tokens (prompt)
- Output tokens (completion)
- Tool call tokens

**Monitor cost:**
- Cost per request
- Daily/weekly cost totals
- Cost by agent/model
- Anomaly detection for unexpected cost spikes

## Best Practices

1. **Start with the basics**: Logging first, then metrics, then tracing
2. **Correlate data**: Use trace_ids to connect logs, metrics, and traces
3. **Set up alerts early**: Catch issues before they affect users
4. **Dashboard everything**: Visualize key metrics for quick insights
5. **Review regularly**: Weekly review of agent performance metrics

## Next Steps

After mastering observability, move to Section 5: Deployment Patterns.