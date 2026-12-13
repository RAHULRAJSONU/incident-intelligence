# API Design

## Overview

NaiveRAG provides a RESTful API for query, document management, and system operations. This guide covers the API endpoints, request/response formats, and authentication.

## 🧪 Practical Lab: API Exploration

### Mini-Project: Build a Minimal API Client

**Goal**: Create a Python client that wraps `/v1/query` and `/v1/search`.

**Steps**:
1. Implement `query(query, api_key, stream=True/False)`
2. Implement `search(query, api_key)`
3. Add basic error handling (401, 429, etc.)

**Test**:
```python
client = NaiveRAGClient(api_key="rag_...")
result = client.query("What is your refund policy?")
print(result.answer)
```

---

### Exercise 1: SSE Client

**Goal**: Build an SSE streaming client.

**Try**: Parse event stream, print tokens as they arrive.

**Bonus**: Add a progress bar showing token count.

---

### Exercise 2: Document Upload

**Goal**: Implement `upload_doc(path, groups=["public"])`.

**Try**: Use `multipart/form-data` with `files=` parameter.

**Test**: Upload a PDF → wait for indexing → query it.

---

### Debugging Tips

- **401 Unauthorized**: Check `x-api-key` header format and key validity
- **429 Too Many Requests**: Reduce request rate or increase rate limit
- **SSE stalls**: Check server logs for errors; add `timeout` in requests
- **CORS errors**: Verify `RAG_CORS_ORIGINS` includes your client origin

---

## When API Calls Fail (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Connection refused | Server not running | Run `python -m rag.cli serve` |
| Empty answers | Cache hit or no results | Check `grounded=False` in response |
| Streaming stops | Server error mid-response | Check `/readyz` health endpoint |
| Slow responses | LLM quota exceeded | Wait or upgrade API key |

---

## Bonus Challenge: API Client CLI

**Goal**: Build a CLI tool that wraps the API.

**Try**: Commands: `query`, `search`, `upload`, `jobs status`. Uses your client library.

## API Structure

### Endpoints

```
/v1/
├── query          POST    Query the RAG system
├── search         POST    Retrieve documents (no LLM)
├── documents      GET     List documents
├── documents      POST    Upload documents
├── documents/{id} DELETE  Delete document
├── jobs/{id}      GET     Get job status
├── feedback       POST    Submit feedback
└── metrics        GET     Prometheus metrics
```

### Web UI

```
/                  GET     Web chat interface
/docs              GET     OpenAPI documentation
/healthz           GET     Liveness probe
/readyz            GET     Readiness probe
```

## Core Endpoints

### 1. Query Endpoint

```http
POST /v1/query
Content-Type: application/json
x-api-key: rag_...
```

#### Request

```json
{
  "query": "What is the refund policy?",
  "history": [
    {"role": "user", "content": "I need help with returns"},
    {"role": "assistant", "content": "I can help. What product are you asking about?"}
  ],
  "filters": {
    "collection": "policies",
    "department": "hr"
  },
  "stream": true
}
```

#### Response (JSON)

```http
HTTP/1.1 200 OK
Content-Type: application/json
```

```json
{
  "answer": "The refund policy allows returns within 30 days...",
  "citations": [
    {
      "index": 1,
      "chunk_id": "abc123...",
      "doc_id": "policy.pdf",
      "title": "Refund Policy",
      "source": "/docs/policy.pdf",
      "page": 3,
      "cited_text": "You may return items within 30 days..."
    }
  ],
  "grounded": true,
  "request_id": "abc123",
  "rewritten_queries": ["refund policy", "return policy"],
  "latency_ms": {
    "query_planning": 150,
    "retrieval": 200,
    "rerank": 50,
    "generation": 800,
    "total": 1200
  },
  "usage": {
    "prompt_tokens": 1024,
    "completion_tokens": 45,
    "total_tokens": 1069
  },
  "cached": false
}
```

#### Response (SSE Streaming)

```http
HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
Connection: keep-alive
```

```
event: message
data: {"type": "meta", "request_id": "abc123", "sources": [...], "rewritten_queries": ["refund policy"], "cached": false}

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
data: {"type": "done", "answer": {"answer": "...", "citations": [...], ...}}
```

### 2. Search Endpoint

```http
POST /v1/search
```

#### Request

```json
{
  "query": "annual leave policy",
  "top_k": 10
}
```

#### Response

```json
{
  "results": [
    {
      "chunk_id": "chunk1",
      "doc_id": "policy.pdf",
      "score": 0.85,
      "text": "Employees are entitled to 15 days of annual leave...",
      "metadata": {
        "title": "Employee Handbook",
        "source": "/docs/handbook.pdf",
        "page": 2
      }
    }
  ]
}
```

### 3. Document Upload

```http
POST /v1/documents
Content-Type: multipart/form-data
```

#### Request

```bash
curl -X POST http://localhost:8000/v1/documents \
  -H "x-api-key: rag_..." \
  -F "files=@policy.pdf" \
  -F "acl_groups=hr" \
  -F 'metadata={"department":"hr","version":"1.0"}'
```

#### Response

```json
{
  "job_id": "job_abc123",
  "status": "pending",
  "message": "Document upload started"
}
```

### 4. Document Management

```http
# List documents
GET /v1/documents

# Delete document
DELETE /v1/documents/{doc_id}
```

### 5. Feedback

```http
POST /v1/feedback
```

#### Request

```json
{
  "request_id": "abc123",
  "rating": 1,
  "comment": "Very helpful!"
}
```

#### Response

```json
{"status": "ok"}
```

### 6. Job Status

```http
GET /v1/jobs/{job_id}
```

#### Response

```json
{
  "job_id": "job_abc123",
  "status": "completed",
  "progress": {
    "added": 1,
    "chunks": 45,
    "pii_redactions": 0
  },
  "result": {
    "added": 1,
    "updated": 0,
    "skipped_unchanged": 0,
    "skipped_duplicate": 0,
    "failed": 0,
    "deleted": 0,
    "chunks": 45,
    "seconds": 2.5
  }
}
```

## Request Models

### Query Request

```python
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

class QueryRequest(BaseModel):
    query: str
    history: List[Dict[str, str]] = []
    filters: Dict[str, Any] = {}
    stream: bool = True
    use_cache: bool = True
```

### Search Request

```python
class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    filters: Dict[str, Any] = {}
```

### Document Upload Request

```python
class DocumentUploadRequest(BaseModel):
    acl_groups: List[str] = ["public"]
    metadata: Dict[str, Any] = {}
    tenant_id: str = "default"
```

### Feedback Request

```python
class FeedbackRequest(BaseModel):
    request_id: str
    rating: int  # 1 or -1
    comment: Optional[str] = None
```

## Response Models

### Answer Response

```python
class AnswerResponse(BaseModel):
    answer: str
    citations: List[Citation]
    grounded: bool
    request_id: str
    rewritten_queries: List[str]
    latency_ms: Dict[str, float]
    usage: Dict[str, int]
    cached: bool
```

### Citation Response

```python
class CitationResponse(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    title: str
    source: str
    page: Optional[int] = None
    cited_text: Optional[str] = None
```

### Document Response

```python
class DocumentResponse(BaseModel):
    doc_id: str
    title: str
    source: str
    mime_type: str
    created_at: str
    acl_groups: List[str]
    metadata: Dict[str, Any]
    chunk_count: int
```

## Authentication

### API Key Header

```http
x-api-key: rag_abc123xyz
```

### Authentication Flow

```python
# security.py
def authenticate(api_key: str) -> Principal:
    """Authenticate API key."""
    
    # Hash the provided key
    key_hash = sha256(api_key)
    
    # Look up in store
    principal = key_store.get(key_hash)
    
    if principal is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    return principal
```

### API Keys File Format

```yaml
# deploy/api_keys.yaml
rag_abc123:
  tenant: acme
  groups: [engineering]
  role: reader

rag_xyz789:
  tenant: acme
  groups: [engineering, hr]
  role: writer

rag_admin001:
  tenant: acme
  groups: [executive]
  role: admin
```

### Key Generation CLI

```bash
# Generate API key
python -m rag.cli keygen \
  --key-id john@acme.com \
  --groups engineering \
  --role writer
```

## Rate Limiting

### Configuration

```python
rate_limit_per_minute: int = 60
```

### Implementation

```python
class RateLimiter:
    def is_allowed(self, key: str) -> bool:
        """Check if request is allowed."""
        # Rate limit logic
        pass

# In endpoint
rate_limiter = RateLimiter(max_requests=60, window_s=60)

if not rate_limiter.is_allowed(principal.key_id):
    raise HTTPException(status_code=429, detail="Rate limit exceeded")
```

## Error Handling

### Error Response Format

```json
{
  "detail": "Error message"
}
```

### Common Errors

| Status | Code | Description |
|--------|------|-------------|
| 400 | `guardrail` | Input validation failed |
| 401 | `auth` | Invalid or missing API key |
| 403 | `auth` | Insufficient permissions |
| 404 | `not_found` | Document not found |
| 429 | `rate_limit` | Rate limit exceeded |
| 500 | `generation_failed` | LLM generation error |
| 503 | `refusal` | LLM refused to answer |

### Error Response Examples

```json
// 400 - Guardrail
{
  "detail": "Query too long (max 4000 chars)"
}

// 401 - Auth
{
  "detail": "Invalid API key"
}

// 403 - Permission
{
  "detail": "Insufficient permissions to upload documents"
}

// 500 - Generation failed
{
  "detail": "GeminiAPIError: Quota exceeded"
}
```

## OpenAPI Documentation

### Auto-generated Docs

```
http://localhost:8000/docs
```

### Example API Call (cURL)

```bash
# Query
curl -X POST http://localhost:8000/v1/query \
  -H "x-api-key: rag_abc123" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the refund policy?",
    "history": [],
    "stream": false
  }'

# Stream query
curl -X POST http://localhost:8000/v1/query \
  -H "x-api-key: rag_abc123" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the refund policy?",
    "stream": true
  }' | jq -c '.'
```

## FastAPI Implementation

### App Setup

```python
# api/app.py
app = FastAPI(
    title="NaiveRAG API",
    description="Production-ready RAG service",
    version="1.0.0"
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(api_router, prefix="/v1")
```

### Endpoint Implementation

```python
# api/endpoints.py
@api_router.post("/query")
async def query(
    request: QueryRequest,
    x_api_key: str = Header(...),
):
    """Query the RAG system."""
    
    # Authenticate
    principal = authenticate(x_api_key)
    
    # Check permissions
    if not principal.can_write() and request.filters:
        raise HTTPException(
            status_code=403,
            detail="Insufficient permissions to use filters"
        )
    
    # Stream or batch
    if request.stream:
        return StreamingResponse(
            rag_service.stream(
                query=request.query,
                principal=principal,
                history=request.history,
                filters=request.filters,
                use_cache=request.use_cache,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
    else:
        answer = await rag_service.answer(
            query=request.query,
            principal=principal,
            history=request.history,
            filters=request.filters,
        )
        return answer.model_dump()
```

## Web UI

### Single Page Application

```html
<!-- rag/api/static/index.html -->
<!DOCTYPE html>
<html>
<head>
    <title>NaiveRAG Chat</title>
</head>
<body>
    <div id="app">
        <!-- Chat interface -->
    </div>
    
    <script>
    // SSE connection
    const eventSource = new EventSource('/v1/query', {
        method: 'POST',
        headers: { 'x-api-key': apiKey },
        body: JSON.stringify({ query: queryInput.value }),
    });
    
    eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        
        if (data.type === 'meta') {
            renderSources(data.sources);
        } else if (data.type === 'text') {
            answerDiv.innerHTML += data.text;
        } else if (data.type === 'done') {
            eventSource.close();
        }
    };
    </script>
</body>
</html>
```

## Best Practices

### 1. Use SSE for Large Responses

```python
# Always use streaming for production
return StreamingResponse(...)
```

### 2. Include Request IDs

```python
# All responses include request_id
{
  "request_id": "abc123",
  "answer": "...",
  ...
}
```

### 3. Cache Responses

```python
# Cache key includes all query parameters
key = cache_key(
    tenant=principal.tenant_id,
    groups=principal.groups,
    query=query,
    filters=filters,
    index_version=index.version,
)
```

### 4. Validate Input

```python
# All endpoints validate input
if len(query) > 4000:
    raise HTTPException(status_code=400, detail="Query too long")
```

## Performance Optimization

### Connection Pooling

```python
# Reuse connections
session = requests.Session()
session.headers.update({"x-api-key": api_key})
```

### Batch Operations

```python
# For bulk uploads
@app.post("/v1/documents/bulk")
async def bulk_upload(files: List[UploadFile]):
    # Process multiple files
    pass
```

## Summary

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/v1/query` | POST | Query RAG system |
| `/v1/search` | POST | Retrieve documents |
| `/v1/documents` | GET | List documents |
| `/v1/documents` | POST | Upload documents |
| `/v1/documents/{id}` | DELETE | Delete document |
| `/v1/jobs/{id}` | GET | Job status |
| `/v1/feedback` | POST | Submit feedback |

**Pro Tip**: Use SSE streaming in production for better user experience. The latency to first token is significantly lower than waiting for the complete response.