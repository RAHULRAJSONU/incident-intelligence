# Streaming Responses

## Overview

NaiveRAG uses Server-Sent Events (SSE) for streaming answers to users. This provides immediate feedback and reduces perceived latency.

## Streaming Format

### Event Types

```json
// Meta information
{"type": "meta", "request_id": "abc123", "sources": [...], "rewritten_queries": [...], "cached": false}

// Text tokens (multiple events)
{"type": "text", "text": "The"}
{"type": "text", "text": " refund"}
{"type": "text", "text": " policy"}
{"type": "text", "text": " is"}
{"type": "text", "text": " 30"}
{"type": "text", "text": " days"}

// Done (final response)
{"type": "done", "answer": {"answer": "...", "citations": [...], "grounded": true, ...}}
```

### Example Full Stream

```json
event: message
data: {"type": "meta", "request_id": "abc123", "sources": [{"index": 1, "title": "Refund Policy", ...}], "rewritten_queries": ["refund policy"], "cached": false}

event: message
data: {"type": "text", "text": "The"}

event: message
data: {"type": "text", "text": " refund"}

event: message
data: {"type": "text", "text": " policy"}

event: message
data: {"type": "text", "text": " allows"}

event: message
data: {"type": "text", "text": " returns"}

event: message
data: {"type": "text", "text": " within"}

event: message
data: {"type": "text", "text": " 30"}

event: message
data: {"type": "text", "text": " days"}

event: message
data: {"type": "text", "text": "."}

event: message
data: {"type": "text", "text": " Items"}

event: message
data: {"type": "text", "text": " must"}

event: message
data: {"type": "text", "text": " be"}

event: message
data: {"type": "text", "text": " in"}

event: message
data: {"type": "text", "text": " original"}

event: message
data: {"type": "text", "text": " condition"}

event: message
data: {"type": "text", "text": "."}

event: message
data: {"type": "text", "text": " [1]"}

event: message
data: {"type": "done", "answer": {"answer": "The refund policy allows returns within 30 days. Items must be in original condition. [1]", "citations": [{"index": 1, ...}], "grounded": true, "request_id": "abc123", "rewritten_queries": ["refund policy"], "latency_ms": {"total": 1523}, "usage": {"prompt_tokens": 1024, "completion_tokens": 45}}}
```

## Streaming Implementation

### LLM Streaming Interface

```python
class BaseLLM(ABC):
    @abstractmethod
    def stream_answer(self, *, system: str, 
                     messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """Yields {"type": "text", "text"} events, then {"type": "done", ...}."""
```

### Gemini Streaming

```python
async def stream_answer(self, *, system: str, 
                       messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
    """Stream Gemini completion."""
    
    gen_config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=self.max_tokens,
    )
    
    async for response in await asyncio.wait_for(
        self.client.models.generate_content_stream(
            model=self.model,
            contents=messages,
            config=gen_config,
            system_instruction=system,
        ),
        timeout=self.timeout
    ):
        # Yield text tokens
        for part in response.parts:
            if part.text:
                yield {"type": "text", "text": part.text}
        
        # Yield final metadata
        if response.usage_metadata:
            yield {
                "type": "done",
                "stop_reason": response.candidates[0].finish_reason,
                "usage": {
                    "prompt_tokens": response.usage_metadata.prompt_token_count,
                    "completion_tokens": response.usage_metadata.candidates_token_count,
                    "total_tokens": response.usage_metadata.total_token_count,
                },
                "model": self.model,
            }
```

### RAG Service Streaming

```python
async def stream(self, query: str, principal: Principal, ...):
    """Event stream: meta → text* → done."""
    
    request_id = uuid.uuid4().hex
    t0 = time.perf_counter()
    
    # ... auth, guardrails, cache lookup ...
    
    plan, results = await self.retrieve(...)
    
    # Build sources (citations)
    sources = [self._citation(i, sc) for i, sc in enumerate(results, start=1)]
    
    # Send meta event
    yield {
        "type": "meta",
        "request_id": request_id,
        "sources": [s.model_dump() for s in sources],
        "rewritten_queries": plan.variants,
        "cached": False,
    }
    
    # Check for abstention
    if not results:
        yield {"type": "text", "text": NO_ANSWER}
        yield {"type": "done", "answer": ...}
        return
    
    # Build messages for LLM
    messages = self._build_messages(plan, query, history, results)
    
    # Stream LLM response
    parts = []
    usage = {}
    
    async for ev in self.llm.stream_answer(system=ANSWER_SYSTEM, messages=messages):
        if ev["type"] == "text":
            parts.append(ev["text"])
            yield {"type": "text", "text": ev["text"]}
        elif ev["type"] == "done":
            usage = ev["usage"]
            yield {"type": "done", "answer": ...}
```

## Frontend Streaming

### JavaScript Implementation

```javascript
// Create SSE connection
const eventSource = new EventSource('/v1/query', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
        'x-api-key': apiKey,
    },
    body: JSON.stringify({
        query: 'What is the refund policy?',
        history: [],
    }),
});

// Listen for events
let fullAnswer = '';

eventSource.onmessage = (event) => {
    const data = JSON.parse(event.data);
    
    switch (data.type) {
        case 'meta':
            // Display sources, rewritten queries
            renderSources(data.sources);
            console.log(`Request ID: ${data.request_id}`);
            console.log(`Rewritten queries: ${data.rewritten_queries}`);
            break;
            
        case 'text':
            // Append text to answer
            fullAnswer += data.text;
            displayAnswer(fullAnswer);
            break;
            
        case 'done':
            // Final answer with citations
            console.log(`Answer latency: ${data.answer.latency_ms.total}ms`);
            console.log(`Token usage: ${data.answer.usage}`);
            eventSource.close();
            break;
            
        case 'error':
            // Handle errors
            console.error(`Error: ${data.message}`);
            eventSource.close();
            break;
    }
};

// Error handling
eventSource.onerror = (error) => {
    console.error('SSE connection error:', error);
    eventSource.close();
};
```

### Stop Button

```javascript
// Allow users to stop streaming
let eventSource;
let abortController;

function stopStreaming() {
    if (eventSource) {
        eventSource.close();
    }
    if (abortController) {
        abortController.abort();
    }
}

// UI button
<button onClick={stopStreaming}>
    Stop generating
</button>
```

## Performance Benefits

### Perceived Latency

| Method | Time to First Token | Total Time | User Experience |
|--------|-------------------|------------|-----------------|
| **Streaming** | ~100-500ms | ~2-3s | Immediate feedback |
| **Batch** | ~2-3s | ~2-3s | Wait for full answer |

### Example Comparison

```python
# Non-streaming (batch)
answer = llm.generate(...)  # Wait 2s for full answer
return answer  # User sees nothing for 2s

# Streaming
yield first_token  # User sees "T" after 200ms
yield next_token   # User sees "he" after 250ms
...                # Continuous feedback
yield final_token  # User sees full answer
```

## Caching with Streaming

### Cache Hit Streaming

```python
key = cache_key(tenant=principal.tenant_id, query=query, filters=filters)

hit = self.cache.get(key)
if hit is not None:
    # Stream cached answer
    yield {"type": "meta", "cached": True, ...}
    yield {"type": "text", "text": hit.answer}
    yield {"type": "done", "answer": hit.model_dump()}
    return

# Cache miss - normal streaming
# ...
```

### Benefits

1. **Immediate response** for cached queries
2. **Same format** for cached/non-cached
3. **Consistent UX** regardless of cache status

## Error Handling

### Streaming Errors

```python
async def stream(self, query: str, principal: Principal, ...):
    try:
        # ... normal streaming ...
    except LLMRefusal as e:
        yield {
            "type": "error",
            "code": "refusal",
            "message": "The model declined to answer this request.",
            "category": e.category,
        }
        return
    except Exception as e:
        yield {
            "type": "error",
            "code": "generation_failed",
            "message": f"{type(e).__name__}: {getattr(e, 'message', str(e))}",
        }
        return
```

### Client-Side Error Display

```javascript
eventSource.onmessage = (event) => {
    const data = JSON.parse(event.data);
    
    if (data.type === 'error') {
        setError(data.message);
        showErrorMessage(data.message);
        eventSource.close();
        return;
    }
    
    // ... normal processing ...
};
```

## Monitoring

### Latency Tracking

```python
latency = {"time_to_first_token": None}

async for ev in self.llm.stream_answer(...):
    if ev["type"] == "text" and latency["time_to_first_token"] is None:
        latency["time_to_first_token"] = (time.perf_counter() - t0) * 1000
    
    # ... yield events ...

# Log latency metrics
log_event("stream_latency", 
          time_to_first_token=latency["time_to_first_token"],
          total_latency=latency["total"])
```

### Metrics to Track

| Metric | Description | Target |
|--------|-------------|--------|
| Time to first token | Latency before first token | <500ms |
| Tokens per second | Generation speed | >20 tok/s |
| Total latency | Full answer time | <3s |

## Streaming in API

### FastAPI Endpoint

```python
@app.post("/v1/query")
async def query(
    request: QueryRequest,
    x_api_key: str = Header(...),
):
    """Stream RAG answer."""
    
    principal = auth.authenticate(x_api_key)
    
    return StreamingResponse(
        rag_service.stream(request.query, principal, history=request.history),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Request-ID": str(uuid.uuid4()),
        },
    )
```

### SSE Format

```python
async def generate_events(stream):
    """Format events as SSE."""
    async for event in stream:
        yield f"data: {json.dumps(event)}\n\n"
```

## Testing Streaming

### Unit Test

```python
def test_streaming():
    service = RAGService(...)
    
    # Mock the LLM
    async def mock_stream(*args, **kwargs):
        yield {"type": "text", "text": "The"}
        yield {"type": "text", "text": " refund"}
        yield {"type": "text", "text": " policy"}
        yield {"type": "done", "answer": {...}}
    
    with patch.object(service.llm, 'stream_answer', side_effect=mock_stream):
        events = []
        async for event in service.stream("query", principal):
            events.append(event)
        
        # Verify events
        assert any(e["type"] == "meta" for e in events)
        assert any(e["type"] == "text" and e["text"] == "The" for e in events)
        assert any(e["type"] == "done" for e in events)
```

### Integration Test

```python
async def test_streaming_full_flow():
    # Create test documents
    await ingest_pipeline.run(test_docs)
    
    # Query
    events = []
    async for event in service.stream("refund policy", principal):
        events.append(event)
    
    # Verify
    meta_events = [e for e in events if e["type"] == "meta"]
    text_events = [e for e in events if e["type"] == "text"]
    done_events = [e for e in events if e["type"] == "done"]
    
    assert len(meta_events) == 1
    assert len(text_events) > 0
    assert len(done_events) == 1
    assert any("refund" in e["text"].lower() for e in text_events)
```

## Best Practices

### 1. Always Send Meta First

```python
# Stream format must be:
# meta → text* → done

yield {"type": "meta", ...}  # First
for token in tokens:
    yield {"type": "text", text=token}  # Middle
yield {"type": "done", ...}  # Last
```

### 2. Handle Cancelation

```python
# Check for cancelation in loop
async for token in llm.stream(...):
    if await request.is_disconnected():
        break
    yield token
```

### 3. Buffer Tokens (Optional)

```python
# For better performance, buffer small tokens
buffer = []
for token in tokens:
    buffer.append(token)
    if len(buffer) >= 3 or token in ".!?":
        yield {"type": "text", "text": "".join(buffer)}
        buffer = []
if buffer:
    yield {"type": "text", "text": "".join(buffer)}
```

### 4. Progress Indicators

```javascript
// Show "thinking" indicator
function renderThinking() {
    return <div className="thinking">
        <span className="dot"></span>
        <span className="dot"></span>
        <span className="dot"></span>
        Thinking...
    </div>;
}
```

## Summary

| Feature | Implementation |
|---------|----------------|
| **Format** | `{"type": "meta"|"text"|"done"|"error", ...}` |
| **Events** | meta → text* → done |
| **Frontend** | EventSource API |
| **API** | StreamingResponse |
| **Caching** | Same format for cached answers |

**Pro Tip**: Streaming dramatically improves user experience. Always use it for production RAG apps, even if the LLM is fast.