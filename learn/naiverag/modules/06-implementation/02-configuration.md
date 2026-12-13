# Configuration

## Overview

NaiveRAG uses a centralized, environment-driven configuration system. This guide covers all configuration options and how to customize the system.

## 🧪 Practical Lab: Configuration Exploration

### Mini-Project: Build a Config Compare Tool

**Goal**: Create a script that shows default vs current config values.

**Steps**:
1. Import `Settings` from `rag.config`
2. Instantiate default settings
3. Override values from `.env` (if exists)
4. Print diff: `key | default | current | changed?`

**Example Output**:
```
KEY                    | DEFAULT         | CURRENT              | CHANGED?
-----------------------|-----------------|----------------------|--------
RAG_GEMINI_API_KEY     | None            | "sk-..."             | ✓
RAG_CHUNK_SIZE         | 512             | 512                  |
RAG_MULTI_QUERY        | 3               | 0                    | ✓
```

---

### Exercise 1: Environment-Specific Config

**Goal**: Create `.env.dev`, `.env.staging`, `.env.prod`.

**Try**: Each file sets appropriate defaults:
- Dev: `RAG_AUTH_DISABLED=true`, `RAG_LOG_LEVEL=DEBUG`
- Prod: `RAG_AUTH_DISABLED=false`, `RAG_LOG_LEVEL=INFO`, `RAG_REDACT_PII=true`

**Bonus**: Write a script that symlinks the right `.env` based on `RAG_ENV`.

---

### Exercise 2: Dynamic Configuration

**Goal**: Adjust settings based on query complexity.

**Try**: If query has >10 words, reduce `RAG_MULTI_QUERY=1` and `RAG_FINAL_TOP_K=4`.

**Hint**: Implement in `rag/service.py` → `stream()` method.

---

### Debugging Tips

- **Check `.env` path**: Use `python -c "from rag.config import get_settings; print(get_settings()._env_file)"`  
- **Verify overrides**: `print(settings.chunk_size)` in your script
- **Missing values**: Ensure no typos in env var names (case-sensitive!)

---

## When Config Breaks (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Wrong model used | Env var typo (e.g., `RAG_GEMINI_MODE` instead of `RAG_GEMINI_MODEL`) | Check spelling |
| API calls failing | `RAG_GEMINI_API_KEY` not set | Run `cp .env.example .env` and edit |
| Auth not working | `RAG_API_KEYS_FILE` missing or wrong path | Verify file exists and is readable |

---

## Bonus Challenge: Config Validation UI

**Goal**: Build a simple HTML page that validates your config before starting the server.

**Try**: Check all required fields, test Gemini API key connectivity, verify embedding model downloads.

## Configuration File

### rag/config.py

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_", 
        env_file=".env", 
        extra="ignore"
    )
    
    # Settings here...
```

**Key Features**:
- Environment variables override defaults
- `.env` file support
- Validation with Pydantic
- Environment-specific settings

## Environment Variable Format

```bash
# Format: RAG_<VARIABLE_NAME>
RAG_GEMINI_API_KEY=your_key_here
RAG_GEMINI_MODEL=gemini-3.5-flash
RAG_CHUNK_SIZE=512
```

## Complete Configuration Reference

### General Settings

```python
# Environment
env: Literal["dev", "staging", "prod"] = "dev"
data_dir: Path = Path("./var")
log_level: str = "INFO"
log_json: bool = True
```

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_ENV` | dev | Environment (dev/staging/prod) |
| `RAG_DATA_DIR` | ./var | Data directory for index/cache |
| `RAG_LOG_LEVEL` | INFO | Logging level |
| `RAG_LOG_JSON` | true | JSON logging |

### LLM Settings

```python
gemini_api_key: SecretStr | None = None
gemini_model: str = "gemini-3.5-flash"
gemini_embedding_model: str = "gemini-embedding-001"
llm_max_tokens: int = 16000
llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
llm_aux_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
llm_timeout_s: float = 120.0
llm_max_retries: int = 3
```

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_GEMINI_API_KEY` | - | Google AI Studio key (required for LLM) |
| `RAG_GEMINI_MODEL` | gemini-3.5-flash | Any Gemini model |
| `RAG_GEMINI_EMBEDDING_MODEL` | gemini-embedding-001 | Embedding model |
| `RAG_LLM_MAX_TOKENS` | 16000 | Max output tokens |
| `RAG_LLM_EFFORT` | medium | Generation effort |
| `RAG_LLM_AUX_EFFORT` | low | Auxiliary call effort |
| `RAG_LLM_TIMEOUT_S` | 120 | API timeout |
| `RAG_LLM_MAX_RETRIES` | 3 | Retry attempts |

### Embedding Settings

```python
embedding_provider: Literal["sentence_transformers", "voyage", "gemini", "hash"] = "sentence_transformers"
embedding_model: str = "BAAI/bge-small-en-v1.5"
embedding_dim: int = 384
embedding_batch_size: int = 64
embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
```

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_EMBEDDING_PROVIDER` | sentence_transformers | Provider (hash/sentence_transformers/voyage/gemini) |
| `RAG_EMBEDDING_MODEL` | BAAI/bge-small-en-v1.5 | Model name |
| `RAG_EMBEDDING_DIM` | 384 | Vector dimension |
| `RAG_EMBEDDING_BATCH_SIZE` | 64 | Batch size for embedding |
| `RAG_EMBEDDING_QUERY_PREFIX` | "Represent this sentence..." | Query prefix |

### Vector Store Settings

```python
vector_store: Literal["local", "qdrant"] = "local"
qdrant_url: str = "http://localhost:6333"
qdrant_api_key: str | None = None
collection: str = "documents"
```

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_VECTOR_STORE` | local | Store type (local/qdrant) |
| `RAG_QDRANT_URL` | http://localhost:6333 | Qdrant URL |
| `RAG_QDRANT_API_KEY` | - | Qdrant API key |
| `RAG_COLLECTION` | documents | Vector collection name |

### Ingestion Settings

```python
chunk_strategy: Literal["recursive", "markdown", "sentence"] = "recursive"
chunk_size: int = 512
chunk_overlap: int = 64
min_chunk_tokens: int = 20
redact_pii: bool = False
near_dup_threshold: float = 0.95
contextual_chunking: bool = False
ingest_workers: int = 4
max_file_mb: int = 50
```

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_CHUNK_STRATEGY` | recursive | Chunking strategy |
| `RAG_CHUNK_SIZE` | 512 | Chunk size in tokens |
| `RAG_CHUNK_OVERLAP` | 64 | Token overlap |
| `RAG_MIN_CHUNK_TOKENS` | 20 | Minimum chunk size |
| `RAG_REDACT_PII` | false | Enable PII redaction |
| `RAG_NEAR_DUP_THRESHOLD` | 0.95 | Near-dup Jaccard threshold |
| `RAG_CONTEXTUAL_CHUNKING` | false | LLM context headers |
| `RAG_INGEST_WORKERS` | 4 | Parallel workers |
| `RAG_MAX_FILE_MB` | 50 | Max file size |

### Retrieval Settings

```python
retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
dense_top_k: int = 40
sparse_top_k: int = 40
rrf_k: int = 60
dense_weight: float = 1.0
sparse_weight: float = 1.0
query_rewrite: bool = True
multi_query: int = 3
hyde: bool = False
reranker: Literal["none", "cross_encoder", "llm"] = "none"
reranker_model: str = "BAAI/bge-reranker-base"
rerank_top_n: int = 20
mmr_lambda: float = 0.7
final_top_k: int = 8
min_relevance: float = 0.0
abstain_min_dense: float = 0.2
abstain_min_sparse: float = 8.0
context_token_budget: int = 12000
neighbor_expansion: int = 0
```

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_RETRIEVAL_MODE` | hybrid | Dense/sparse/hybrid |
| `RAG_DENSE_TOP_K` | 40 | Dense results per query |
| `RAG_SPARSE_TOP_K` | 40 | Sparse results |
| `RAG_RRF_K` | 60 | RRF smoothing constant |
| `RAG_DENSE_WEIGHT` | 1.0 | Dense retrieval weight |
| `RAG_SPARSE_WEIGHT` | 1.0 | Sparse retrieval weight |
| `RAG_QUERY_REWRITE` | true | Enable query rewriting |
| `RAG_MULTI_QUERY` | 3 | Number of query variants |
| `RAG_HYDE` | false | Enable HyDE |
| `RAG_RERANKER` | none | Reranker type |
| `RAG_RERANKER_MODEL` | BAAI/bge-reranker-base | Reranker model |
| `RAG_RERANK_TOP_N` | 20 | Rerank top N |
| `RAG_MMR_LAMBDA` | 0.7 | MMR diversity tradeoff |
| `RAG_FINAL_TOP_K` | 8 | Final results |
| `RAG_MIN_RELEVANCE` | 0.0 | Minimum RRF score |
| `RAG_ABSTAIN_MIN_DENSE` | 0.2 | Dense abstain threshold |
| `RAG_ABSTAIN_MIN_SPARSE` | 8.0 | Sparse abstain threshold |
| `RAG_CONTEXT_TOKEN_BUDGET` | 12000 | Context window |
| `RAG_NEIGHBOR_EXPANSION` | 0 | Context neighbor expansion |

### Serving Settings

```python
api_keys_file: Path | None = None
auth_disabled: bool = False
rate_limit_per_minute: int = 60
cache_ttl_s: int = 3600
cache_max_entries: int = 5000
max_query_chars: int = 4000
max_history_turns: int = 6
cors_origins: list[str] = ["*"]
```

| Variable | Default | Notes |
|----------|---------|-------|
| `RAG_API_KEYS_FILE` | - | API keys YAML file |
| `RAG_AUTH_DISABLED` | false | Disable auth (dev only) |
| `RAG_RATE_LIMIT_PER_MINUTE` | 60 | Rate limit |
| `RAG_CACHE_TTL_S` | 3600 | Cache TTL (seconds) |
| `RAG_CACHE_MAX_ENTRIES` | 5000 | Max cache entries |
| `RAG_MAX_QUERY_CHARS` | 4000 | Max query length |
| `RAG_MAX_HISTORY_TURNS` | 6 | Conversation history |
| `RAG_CORS_ORIGINS` | ["*"] | CORS allowed origins |

## Configuration Examples

### 1. Development Environment

```bash
# .env
RAG_ENV=dev
RAG_LOG_LEVEL=DEBUG
RAG_AUTH_DISABLED=true
RAG_CORS_ORIGINS=*
RAG_EMBEDDING_PROVIDER=hash
```

### 2. Production Environment

```bash
# .env
RAG_ENV=prod
RAG_LOG_LEVEL=INFO
RAG_LOG_JSON=true
RAG_GEMINI_API_KEY=your_key_here
RAG_EMBEDDING_PROVIDER=gemini
RAG_EMBEDDING_MODEL=gemini-embedding-001
RAG_REDACT_PII=true
RAG_AUTH_DISABLED=false
RAG_API_KEYS_FILE=/etc/rag/api_keys.yaml
RAG_RATE_LIMIT_PER_MINUTE=60
RAG_CACHE_TTL_S=3600
RAG_VECTOR_STORE=qdrant
RAG_QDRANT_URL=http://qdrant:6333
RAG_CHUNK_SIZE=512
RAG_CHUNK_OVERLAP=64
RAG_MULTI_QUERY=3
RAG_MMR_LAMBDA=0.7
```

### 3. Custom Embeddings

```bash
# Sentence Transformers
RAG_EMBEDDING_PROVIDER=sentence_transformers
RAG_EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
RAG_EMBEDDING_DIM=768

# Voyage AI
RAG_EMBEDDING_PROVIDER=voyage
RAG_EMBEDDING_MODEL=voyage-2
```

### 4. Local Vector Store (Default)

```bash
RAG_VECTOR_STORE=local
```

### 5. Qdrant for Production

```bash
RAG_VECTOR_STORE=qdrant
RAG_QDRANT_URL=http://qdrant:6333
RAG_QDRANT_API_KEY=your_api_key
```

## Programmatic Configuration

### Creating Settings

```python
from rag.config import get_settings

# Load from environment
settings = get_settings()

# Override specific values
settings.chunk_size = 256
settings.chunk_overlap = 32
```

### Custom Settings

```python
from rag.config import Settings
from pydantic import SecretStr

class CustomSettings(Settings):
    custom_field: str = "custom_value"

settings = CustomSettings(
    gemini_api_key=SecretStr("your_key"),
    chunk_size=512,
)
```

## Dynamic Configuration

### Reloading Settings

```python
# Settings are cached with lru_cache
# To reload:
from rag.config import get_settings

# Clear cache
get_settings.cache_clear()

# Reload
settings = get_settings()
```

### Per-Request Configuration

```python
# Not recommended - use separate instances
class PerTenantSettings:
    def __init__(self, tenant_id: str):
        self.base_settings = get_settings()
        self.tenant_id = tenant_id
    
    @property
    def chunk_size(self) -> int:
        # Tenant-specific chunk size
        if self.tenant_id == "acme":
            return 512
        return 256
```

## Validation

### Built-in Validation

```python
# Environment must be valid
settings = Settings(env="invalid")  # Raises ValidationError

# API key required for gemini embeddings
settings = Settings(
    embedding_provider="gemini",
    gemini_api_key=None
)  # Raises RuntimeError at runtime
```

### Custom Validation

```python
class Settings(BaseSettings):
    # ... fields ...
    
    @model_validator(mode='after')
    def validate_production(self):
        if self.env == "prod" and self.auth_disabled:
            raise ValueError("Cannot disable auth in production")
        
        if self.env == "prod" and not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY required in production")
        
        return self
```

## Common Configuration Tasks

### 1. Reduce Latency

```bash
RAG_MULTI_QUERY=0        # Disable multi-query
RAG_HYDE=false           # Disable HyDE
RAG_RERANKER=none        # Disable reranking
RAG_FINAL_TOP_K=4        # Reduce results
```

### 2. Improve Recall

```bash
RAG_MULTI_QUERY=5        # More query variants
RAG_DENSE_TOP_K=60       # More dense results
RAG_SPARSE_TOP_K=60      # More sparse results
RAG_FINAL_TOP_K=16       # More final results
```

### 3. Reduce LLM Costs

```bash
RAG_CACHE_TTL_S=7200     # Longer cache (2 hours)
RAG_MULTI_QUERY=1        # Fewer variants
RAG_HYDE=false           # Disable HyDE
RAG_LLM_EFFORT=low       # Lower effort
```

### 4. Enable PII Redaction

```bash
RAG_REDACT_PII=true
```

## Environment File Template

```bash
# .env.example
# Environment
RAG_ENV=dev
RAG_DATA_DIR=./var
RAG_LOG_LEVEL=INFO
RAG_LOG_JSON=true

# LLM
RAG_GEMINI_API_KEY=your_api_key_here
RAG_GEMINI_MODEL=gemini-3.5-flash

# Embeddings
RAG_EMBEDDING_PROVIDER=gemini
RAG_EMBEDDING_MODEL=gemini-embedding-001

# Ingestion
RAG_CHUNK_STRATEGY=recursive
RAG_CHUNK_SIZE=512
RAG_CHUNK_OVERLAP=64
RAG_REDACT_PII=false

# Retrieval
RAG_RETRIEVAL_MODE=hybrid
RAG_MULTI_QUERY=3
RAG_MMR_LAMBDA=0.7

# Serving
RAG_AUTH_DISABLED=true
RAG_CORS_ORIGINS=*
```

## Testing with Custom Configuration

```python
def test_custom_config():
    from rag.config import Settings
    from pydantic import SecretStr
    
    settings = Settings(
        gemini_api_key=SecretStr("test_key"),
        chunk_size=256,
        embedding_provider="hash",
        embedding_dim=128,
    )
    
    assert settings.chunk_size == 256
```

## Summary

| Category | Key Variables |
|----------|---------------|
| **LLM** | GEMINI_API_KEY, GEMINI_MODEL |
| **Embeddings** | EMBEDDING_PROVIDER, EMBEDDING_MODEL |
| **Ingestion** | CHUNK_STRATEGY, CHUNK_SIZE |
| **Retrieval** | RETRIEVAL_MODE, MULTI_QUERY |
| **Serving** | AUTH_DISABLED, API_KEYS_FILE |

**Pro Tip**: Always use environment variables in production. Keep `.env` out of version control with `.gitignore`.