# Code Structure

## Overview

NaiveRAG follows a clean architecture with clear separation of concerns. This guide explains the code structure and module relationships.

## 🧪 Practical Lab: Code Structure Navigation

### Mini-Project: Trace a Query Through the Code

**Goal**: Understand how a query flows through the codebase.

**Steps**:

1. Start at `cli.py` → `query()` method
2. Follow the call chain: `RAGService.answer()` → `retrieve()` → `HybridRetriever.retrieve()`
3. Identify where each module is called: `service.py`, `retrieval/hybrid.py`, `stores/local.py`
4. Map the data transformations: `QueryPlan` → `ScoredChunk` → `Answer`

**Diagram Exercise**: Draw the call chain on paper or in a note.

---

### Exercise 1: Add a New Embedding Provider

**Goal**: Implement a new embedder (e.g., OpenAI embeddings).

**Steps**:
1. Create `rag/embeddings/openai.py` with `class OpenAIEmbedder(Embedder)`
2. Implement `_embed()` method
3. Register in `build_embedder()` in `rag/embeddings.py`
4. Test with `RAG_EMBEDDING_PROVIDER=openai`

---

### Exercise 2: Add a New Document Loader

**Goal**: Add support for `.rst` (reStructuredText) files.

**Steps**:
1. Read `rag/ingestion/loaders.py` to understand the `@register` pattern
2. Implement `load_rst()` function
3. Test with a sample `.rst` file

---

### Debugging Tips

- **Use `print()` or `logging.debug()`** in key methods to trace execution
- **Check type hints** — they reveal what data structures are expected
- **Look for `@abstractmethod`** — you must implement those methods

---

## When Code Changes Break Things (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| `AttributeError` | Missing method in interface | Check ABC class and implement all methods |
| Wrong data type | Input/output mismatch | Check type hints in function signature |
| Import error | File moved or renamed | Update import paths |

---

## Bonus Challenge: Rewrite a Module

**Goal**: Rewrite `embedding.py` to use a different library (e.g., Hugging Face Transformers instead of Sentence Transformers).

**Try**: Same interface, different implementation. Test with same queries.

## Directory Structure

```
rag/
├── config.py              # Settings (env-driven)
├── models.py              # Domain models
├── embeddings.py          # Embedding providers + cache
├── index.py               # Index management
├── service.py             # Online query orchestration
├── guardrails.py          # Input/output validation
├── cache.py               # Response caching
├── security.py            # Authentication & auth
├── observability.py       # Logging & metrics
├── tokens.py              # Token counting
├── cli.py                 # CLI commands
├── api/                   # FastAPI endpoints
│   ├── app.py
│   ├── endpoints.py
│   └── static/            # Web UI
├── ingestion/             # Offline pipeline
│   ├── __init__.py
│   ├── loaders.py         # Document loaders
│   ├── cleaning.py        # Text normalization
│   ├── chunking.py        # Chunking strategies
│   ├── pipeline.py        # Ingestion pipeline
│   └── registry.py        # Metadata registry
├── embeddings.py          # Embedding providers
├── stores/                # Vector & BM25 stores
│   ├── __init__.py
│   ├── base.py
│   ├── local.py           # Local vector store
│   ├── qdrant.py          # Qdrant integration
│   └── bm25.py            # BM25 implementation
├── retrieval/             # Query pipeline
│   ├── __init__.py
│   ├── context.py         # Context assembly
│   ├── hybrid.py          # Hybrid retrieval
│   ├── query_transform.py # Query planning
│   └── rerank.py          # Reranking
├── generation/            # Answer generation
│   ├── __init__.py
│   ├── llm.py             # LLM interface
│   ├── gemini.py          # Gemini implementation
│   └── prompts.py         # System prompts
├── evaluation/            # Evaluation harness
│   ├── __init__.py
│   ├── metrics.py         # Retrieval metrics
│   └── judge.py           # LLM-as-judge
└── tests/                 # Test suite
    ├── __init__.py
    ├── test_ingestion.py
    ├── test_retrieval.py
    └── test_generation.py
```

## Core Modules

### 1. Models (models.py)

Domain models used throughout the system.

```python
class Section(BaseModel):
    """A logical piece of a raw document."""
    text: str
    page: int | None = None
    heading_path: list[str] = []
    kind: str = "text"  # text | table | code

class Document(BaseModel):
    """A source document after loading, before chunking."""
    doc_id: str
    source: str
    title: str
    mime_type: str
    sections: list[Section]
    content_hash: str
    tenant_id: str = "default"
    acl_groups: list[str] = ["public"]
    metadata: dict[str, Any] = {}

class Chunk(BaseModel):
    """The unit of retrieval."""
    chunk_id: str
    doc_id: str
    text: str              # Text shown to LLM
    embed_text: str | None # Text that is embedded
    ordinal: int
    token_count: int
    tenant_id: str
    acl_groups: list[str]
    metadata: dict[str, Any]

class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    scores: dict[str, float]

class Principal(BaseModel):
    """Authenticated caller."""
    key_id: str
    tenant_id: str = "default"
    groups: list[str] = ["public"]
    role: str = "reader"

class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    title: str
    source: str
    page: int | None = None
    cited_text: str | None = None

class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    request_id: str
    rewritten_queries: list[str]
    latency_ms: dict[str, float]
    usage: dict[str, int]
    cached: bool
```

### 2. Configuration (config.py)

Centralized configuration with environment variable support.

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_", 
        env_file=".env", 
        extra="ignore"
    )
    
    # LLM settings
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash"
    
    # Embedding settings
    embedding_provider: Literal["sentence_transformers", "voyage", "gemini", "hash"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    
    # Ingestion settings
    chunk_strategy: Literal["recursive", "markdown", "sentence"] = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64
    
    # Retrieval settings
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    
    # Serving settings
    api_keys_file: Path | None = None
    auth_disabled: bool = False
```

### 3. Index Management (index.py)

Coordinates vector store, BM25, and registry.

```python
class Index:
    def __init__(self, settings: Settings):
        self.embedder = build_embedder(settings)
        self.vectors = build_vector_store(settings, self.embedder.dim)
        self.bm25 = build_bm25_store(settings)
        self.registry = build_registry(settings)
        self.write_lock = threading.Lock()
    
    def add_chunks(self, chunks: list[Chunk]):
        """Add chunks to all stores."""
        # Embed chunks
        texts = [c.embed_text or c.text for c in chunks]
        vectors = self.embedder.embed_documents(texts)
        
        # Upsert to vector store
        self.vectors.upsert(...)
        
        # Add to BM25
        self.bm25.add_texts(...)
        
        # Register in metadata store
        self.registry.upsert_document(...)
    
    def delete_doc(self, doc_id: str):
        """Delete a document from all stores."""
        self.vectors.delete_doc(doc_id)
        self.bm25.delete_doc(doc_id)
        self.registry.delete_document(doc_id)
```

### 4. Ingestion Pipeline (ingestion/pipeline.py)

Offline document processing.

```python
class IngestionPipeline:
    def __init__(self, settings: Settings, index: Index, llm=None):
        self.s = settings
        self.index = index
        self.llm = llm
    
    def iter_directory(self, root: Path, ...) -> Iterable[SourceItem]:
        """Discover documents in directory."""
    
    def run(self, items: Iterable[SourceItem], ...) -> IngestReport:
        """Process documents through ingestion pipeline."""
        # Discover
        # Load
        # Clean
        # Dedup
        # Chunk
        # Embed
        # Index
```

### 5. Online Query Service (service.py)

Online query orchestration.

```python
class RAGService:
    def __init__(self, settings: Settings, index: Index, llm: LLM | None):
        self.s = settings
        self.index = index
        self.llm = llm
        self.retriever = HybridRetriever(settings, index)
        self.reranker = build_reranker(settings, llm)
        self.cache = TTLCache(settings.cache_max_entries, settings.cache_ttl_s)
    
    async def retrieve(self, query: str, principal: Principal, ...) -> tuple[QueryPlan, list[ScoredChunk]]:
        """Retrieve relevant documents."""
    
    async def stream(self, query: str, principal: Principal, ...) -> AsyncIterator[dict[str, Any]]:
        """Stream answer with citations."""
    
    async def answer(self, query: str, principal: Principal, ...) -> Answer:
        """Non-streaming convenience wrapper."""
```

### 6. Hybrid Retrieval (retrieval/hybrid.py)

Dense + sparse search with RRF.

```python
class HybridRetriever:
    def __init__(self, settings: Settings, index: Index):
        self.s = settings
        self.index = index
    
    async def retrieve(self, plan: QueryPlan, flt: SearchFilter) -> list[ScoredChunk]:
        """Combine dense and sparse search with RRF."""
        # Dense search for each query variant
        # Sparse search
        # Fuse with RRF
```

### 7. Generation (generation/)

LLM integration.

```python
class BaseLLM(ABC):
    @abstractmethod
    async def aparse(self, *, system: str, prompt: str, 
                    schema: type[T], max_tokens: int) -> T:
    
    @abstractmethod
    def complete(self, *, system: str, prompt: str, 
                max_tokens: int) -> str:
    
    @abstractmethod
    def stream_answer(self, *, system: str, 
                     messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:

class GeminiLLM(BaseLLM):
    """Gemini LLM implementation."""
```

## Module Relationships

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI (api/app.py)                  │
│  ┌──────────────────┐  ┌──────────────────┐            │
│  │   /v1/query      │  │   /v1/documents  │            │
│  │   /v1/search     │  │   /v1/feedback   │            │
│  └──────────────────┘  └──────────────────┘            │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│                 RAGService (service.py)                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  retrieve()  │  │   stream()   │  │   answer()   │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
│         │                  │                  │          │
│         └──────────────────┴──────────────────┘          │
└───────────────────────────┬─────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
┌───────▼───────┐ ┌───────▼───────┐ ┌───────▼───────┐
│ HybridRetriever│ │   Reranker   │ │   Cache      │
└───────────────┘ └──────────────┘ └──────────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
┌───────▼───────┐ ┌───────▼───────┐ ┌───────▼───────┐
│  Index        │ │  Embedder    │ │  Registry    │
└───────────────┘ └──────────────┘ └──────────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
┌───────▼───────┐ ┌───────▼───────┐ ┌───────▼───────┐
│ Vector Store  │ │  Embedding   │ │  Metadata    │
│ (local/Qdrant)│ │   Cache      │ │   Store      │
└───────────────┘ └──────────────┘ └──────────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                   ┌────────▼────────┐
                   │  Ingestion      │
                   │  Pipeline       │
                   └────────┬────────┘
                            │
                   ┌────────▼────────┐
                   │   Document      │
                   │   Loaders       │
                   └─────────────────┘
```

## Key Patterns

### 1. Dataclasses for Configuration

```python
@dataclass
class ChunkerConfig:
    strategy: str = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_chunk_tokens: int = 20
```

### 2. Context Managers for Locking

```python
class Index:
    def __init__(self, ...):
        self.write_lock = threading.Lock()
    
    def add_chunks(self, chunks):
        with self.write_lock:
            # Thread-safe write
            self.vectors.upsert(...)
```

### 3. Async/Await for I/O

```python
async def retrieve(self, query: str, principal: Principal):
    # Network I/O (vector search, LLM)
    await asyncio.gather(
        self._dense(query, flt),
        self._sparse(query, flt)
    )
```

### 4. Strategy Pattern for Embeddings

```python
def build_embedder(s: Settings) -> Embedder:
    if s.embedding_provider == "hash":
        return HashEmbedder(s.embedding_dim)
    elif s.embedding_provider == "gemini":
        return GeminiEmbedder(...)
    else:
        return SentenceTransformerEmbedder(...)
```

### 5. Interface Abstraction

```python
# All stores implement the same interface
class VectorStore(ABC):
    @abstractmethod
    def upsert(self, ids: list[str], vectors: np.ndarray, payloads: list[dict]): ...
    
    @abstractmethod
    def search(self, query: np.ndarray, k: int, filter: SearchFilter) -> list[ScoredChunk]: ...
```

## CLI Structure

```python
# cli.py
class CLI:
    @staticmethod
    async def ingest(path: str, tenant_id: str, groups: list[str]):
        """Ingest documents from directory."""
    
    @staticmethod
    async def query(query: str, history: list[str]):
        """Query the RAG system."""
    
    @staticmethod
    async def search(query: str):
        """Search only (no LLM generation)."""
    
    @staticmethod
    async def serve(host: str, port: int):
        """Start the FastAPI server."""
```

## Testing Structure

```python
# tests/test_ingestion.py
def test_document_loading():
    # Test loaders

def test_chunking():
    # Test chunking strategies

def test_deduplication():
    # Test exact/near-dup

# tests/test_retrieval.py
def test_dense_search():
    # Test vector search

def test_sparse_search():
    # Test BM25

def test_rrf():
    # Test RRF fusion

# tests/test_generation.py
def test_gemini_integration():
    # Test Gemini LLM

def test_streaming():
    # Test streaming responses
```

## Extension Points

### Adding a New Embedding Provider

```python
# 1. Implement Embedder interface
class MyEmbedder(Embedder):
    def _embed(self, texts, is_query):
        # Your implementation
    
    @property
    def dim(self) -> int:
        return 768

# 2. Register in build_embedder()
elif s.embedding_provider == "my-provider":
    inner = MyEmbedder(...)
```

### Adding a New Document Loader

```python
# 1. Implement loader function
@register(".myformat")
def load_myformat(data: bytes, filename: str):
    # Your parsing logic
    return title, [Section(...)]

# 2. Supported extensions automatically updated
```

## Best Practices

### 1. Separate Concerns

- **Models**: Pure data classes
- **Services**: Business logic
- **Stores**: Data access
- **API**: HTTP interface

### 2. Dependency Injection

```python
# Services accept dependencies, don't create them
class RAGService:
    def __init__(self, settings, index, llm):
        self.settings = settings
        self.index = index
        self.llm = llm
```

### 3. Type Hints

```python
# Always use type hints
def search(query: str, k: int) -> list[ScoredChunk]:
    ...
```

### 4. Async for I/O

```python
# Use async for network operations
async def query_llm(prompt: str) -> str:
    # Network I/O
```

## Summary

| Layer | Responsibility |
|-------|----------------|
| **Models** | Data structures |
| **Config** | Settings + env vars |
| **Index** | Store coordination |
| **Ingestion** | Offline processing |
| **Retrieval** | Query processing |
| **Generation** | LLM integration |
| **API** | HTTP interface |

**Pro Tip**: The code structure follows clean architecture principles - core logic is separated from infrastructure concerns (FastAPI, database, etc.).