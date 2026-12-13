# Access Control & ACL

## Overview

NaiveRAG implements document-level access control using tenant IDs and ACL groups. This enables multi-tenancy and permission-based document isolation.

## 🧪 Practical Lab: Access Control & ACL

### Mini-Project: Build a Tiny ACL System

**Goal**: Create a document-level access control system with tenants and groups.

**Steps**:

1. Define `Document` and `Principal` models with `tenant_id` and `acl_groups`
2. Implement `check_access(principal, document)` to verify permissions
3. Build a `SearchFilter` to pre-filter documents by ACL

**Test**:
```python
# Documents
docs = [
    Document(tenant="acme", acl_groups=["public"]),
    Document(tenant="acme", acl_groups=["engineering"]),
    Document(tenant="globex", acl_groups=["public"]),
]

# Principals
p1 = Principal(tenant="acme", groups=["public"])
p2 = Principal(tenant="acme", groups=["engineering"])
p3 = Principal(tenant="globex", groups=["public"])

# Check access
assert check_access(p1, docs[0])  # acme:public can see public doc
assert not check_access(p1, docs[1])  # acme:public cannot see engineering doc
assert not check_access(p1, docs[2])  # acme user cannot see globex docs
```

---

### Exercise 1: Tenant Isolation

**Goal**: Ensure users can only see their tenant's documents.

**Try**: Upload docs for two tenants. Query from tenant A — verify no tenant B docs.

**Hint**: Use `SearchFilter(tenant_id=principal.tenant_id)` in vector/BM25 search.

---

### Exercise 2: Group-Based Access

**Goal**: Implement group-level permissions.

**Try**:
```python
# Group hierarchy
public < engineering < hr < executive
```

**Question**: Should `hr` user see `engineering` docs? If not, add explicit group list.

---

### Debugging Tips

- **Always show `tenant_id` in logs** (for multi-tenant debugging)
- **Cache group lookups** (API key to Principal is expensive if done per-query)
- **Test with `ACL_DISABLED=true`** in dev, but always enable in prod

---

## When ACL Fails (and Fixes)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Wrong docs shown | ACL filter not applied | Add `SearchFilter` before search |
| Missing docs | User groups not loaded correctly | Verify key store YAML |
| Slow searches | ACL filter not indexed | Use vector store metadata filtering |

---

## Bonus Challenge: Dynamic ACL

**Goal**: Update ACL without re-indexing.

**Idea**: Store ACL in Redis or DB, check at query time.

**Try**: Implement `get_acl_groups(key_id)` that fetches from external source.

## Two-Level Access Control

### 1. Tenant Isolation

Each document belongs to a **tenant**:

```python
class Document(BaseModel):
    doc_id: str
    tenant_id: str = "default"  # Tenant identifier
    acl_groups: list[str] = ["public"]
    # ...

class Chunk(BaseModel):
    chunk_id: str
    tenant_id: str = "default"  # Inherited from document
    acl_groups: list[str] = ["public"]
    # ...
```

**Purpose**: Completely separate data between tenants.

**Example**:
- Tenant `acme`: Company A documents
- Tenant `globex`: Company B documents
- Tenant `default`: Public documents

### 2. ACL Groups

Each document belongs to one or more **ACL groups**:

```python
Document {
    tenant_id: "acme",
    acl_groups: ["engineering", "hr"],  # Access groups
}
```

**Purpose**: Fine-grained permissions within a tenant.

**Example**:
- `public`: Everyone in tenant
- `engineering`: Engineering team only
- `hr`: HR team only
- `executive`: Executive team only

## Principal Model

### Authenticated User

```python
class Principal(BaseModel):
    key_id: str
    tenant_id: str = "default"
    groups: list[str] = ["public"]
    role: str = "reader"  # reader | writer | admin
```

**Fields**:
- **key_id**: API key identifier
- **tenant_id**: User's tenant
- **groups**: User's ACL groups
- **role**: Permission level

### Example Principals

```python
# Public user (limited access)
Principal(
    key_id="public_api_key",
    tenant_id="default",
    groups=["public"],
    role="reader"
)

# Engineering team member
Principal(
    key_id="john@acme.com",
    tenant_id="acme",
    groups=["engineering"],
    role="reader"
)

# HR admin
Principal(
    key_id="hr_admin@acme.com",
    tenant_id="acme",
    groups=["hr", "executive"],
    role="admin"
)

# Writer (can upload documents)
Principal(
    key_id="scanner@acme.com",
    tenant_id="acme",
    groups=["engineering"],
    role="writer"
)
```

## Search Filter

### ACL Pre-filtering

```python
@dataclass
class SearchFilter:
    tenant_id: str
    acl_groups: list[str]
    doc_ids: list[str] | None = None
    metadata: dict[str, Any] = None
```

### Vector Store Filter

```python
def _dense(self, text: str, flt: SearchFilter) -> list[ScoredChunk]:
    """Dense search with ACL pre-filtering."""
    vec = self.index.embedder.embed_query(text)
    
    # Build filter
    filter_dict = {
        "tenant_id": flt.tenant_id,
        "acl_groups": {"$in": flt.groups}
    }
    
    return self.index.vectors.search(vec, self.s.dense_top_k, 
                                     SearchFilter(**filter_dict))
```

### BM25 Filter

```python
def sparse_search(index: BM25, vectors: VectorStore, 
                  query: str, k: int, flt: SearchFilter) -> list[ScoredChunk]:
    """Sparse search with ACL filtering."""
    
    # Get document IDs accessible by user
    accessible_docs = index.docs_with_groups(
        tenant_id=flt.tenant_id,
        groups=flt.groups
    )
    
    # Search within accessible docs
    return index.search(query, k, filter_docs=accessible_docs)
```

## Implementation in Retrieval

### Pre-filtering Flow

```
User Query
    ↓
Extract Principal (tenant_id, groups)
    ↓
Build SearchFilter
    ↓
Vector Store: Filter by tenant_id + groups
    ↓
BM25: Filter by tenant_id + groups
    ↓
Return only accessible documents
```

### Code Implementation

```python
async def retrieve(self, query: str, principal: Principal, ...):
    flt = SearchFilter(
        tenant_id=principal.tenant_id,
        acl_groups=principal.groups,
    )
    
    # Dense search with ACL filter
    dense_results = self._dense(query, flt)
    
    # Sparse search with ACL filter
    sparse_results = self._sparse(query, flt)
    
    # Combine with RRF (ACL already applied)
    fused = reciprocal_rank_fusion([...])
    
    return fused
```

## Key Management

### API Key Storage

```python
# Security.py
class KeyStore:
    def __init__(self, api_keys_file: Path | None):
        self._keys: dict[str, Principal] = {}
        self._load_keys(api_keys_file)
    
    def _load_keys(self, path: Path | None):
        """Load API keys from YAML file."""
        if not path:
            return
        
        with open(path) as f:
            keys = yaml.safe_load(f)
        
        for key_id, data in keys.items():
            # Store SHA-256 hash, not raw key
            key_hash = sha256(key_id)
            self._keys[key_hash] = Principal(
                key_id=key_id,
                tenant_id=data["tenant"],
                groups=data.get("groups", ["public"]),
                role=data.get("role", "reader"),
            )
```

### Authentication

```python
def authenticate(api_key: str) -> Principal:
    """Authenticate API key and return Principal."""
    
    # Hash the provided key
    key_hash = sha256(api_key)
    
    # Look up in store (constant-time comparison)
    principal = self._keys.get(key_hash)
    
    if principal is None:
        raise AuthenticationError("Invalid API key")
    
    return principal
```

### Constant-Time Comparison

```python
def constant_time_compare(a: str, b: str) -> bool:
    """Prevent timing attacks."""
    if len(a) != len(b):
        return False
    
    result = 0
    for x, y in zip(a, b):
        result |= ord(x) ^ ord(y)
    
    return result == 0
```

## Role-Based Permissions

### Permission Levels

| Role | Can Read | Can Write | Can Admin |
|------|----------|-----------|-----------|
| reader | ✅ | ❌ | ❌ |
| writer | ✅ | ✅ | ❌ |
| admin | ✅ | ✅ | ✅ |

### Implementation

```python
class Principal(BaseModel):
    role: str = "reader"
    
    def can_write(self) -> bool:
        return self.role in ("writer", "admin")
    
    def can_admin(self) -> bool:
        return self.role == "admin"
```

### Usage

```python
# Check write permission before upload
if not principal.can_write():
    raise PermissionError("Insufficient permissions to upload documents")

# Check admin permission for system operations
if not principal.can_admin():
    raise PermissionError("Admin access required")
```

## Multi-Tenancy Scenarios

### Scenario 1: SaaS Application

```
Tenant: acme-corp
  - Engineering docs (engineering group)
  - HR docs (hr group)
  - Public docs (public group)

Tenant: globex-inc
  - Sales docs (sales group)
  - Finance docs (finance group)
```

**Isolation**: Acme users cannot access Globex documents.

### Scenario 2: Internal Knowledge Base

```
Tenant: company-default
  - Engineering docs (engineering group)
  - HR docs (hr group)
  - Executive docs (executive group)

Users:
  - John (engineering) → Access: engineering
  - Jane (hr) → Access: hr
  - Bob (executive) → Access: engineering, hr, executive
```

### Scenario 3: Mixed Tenants

```
Tenant: default (public)
  - General documentation

Tenant: partner-a
  - Partner-specific docs
```

## Security Best Practices

### 1. API Key Hashing

```python
# Store SHA-256 hash
stored_hash = sha256(api_key)

# Never store raw keys
```

### 2. Constant-Time Comparison

```python
# Prevent timing attacks
constant_time_compare(stored_hash, provided_hash)
```

### 3. Principle of Least Privilege

```python
# Default to reader role
role: str = "reader"

# Only grant writer/admin when needed
```

### 4. Tenant ID Validation

```python
# Validate tenant ID format
if not re.match(r"^[a-zA-Z0-9_-]+$", tenant_id):
    raise ValueError("Invalid tenant ID")
```

## Testing

### Unit Tests

```python
def test_tenant_isolation():
    # Create documents for two tenants
    tenant_a_doc = Document(tenant_id="tenant_a", acl_groups=["public"])
    tenant_b_doc = Document(tenant_id="tenant_b", acl_groups=["public"])
    
    # User from tenant_a should not see tenant_b docs
    filter_a = SearchFilter(tenant_id="tenant_a", acl_groups=["public"])
    
    results = retrieve("query", filter_a)
    
    assert all(c.chunk.doc_id != tenant_b_doc.doc_id for c in results)

def test_acl_groups():
    # Create documents with different ACL groups
    public_doc = Document(tenant_id="acme", acl_groups=["public"])
    engineering_doc = Document(tenant_id="acme", acl_groups=["engineering"])
    
    # Public user should only see public doc
    public_filter = SearchFilter(tenant_id="acme", acl_groups=["public"])
    public_results = retrieve("query", public_filter)
    assert public_doc.doc_id in [c.chunk.doc_id for c in public_results]
    assert engineering_doc.doc_id not in [c.chunk.doc_id for c in public_results]
    
    # Engineering user should see both
    eng_filter = SearchFilter(tenant_id="acme", acl_groups=["engineering", "public"])
    eng_results = retrieve("query", eng_filter)
    assert public_doc.doc_id in [c.chunk.doc_id for c in eng_results]
    assert engineering_doc.doc_id in [c.chunk.doc_id for c in eng_results]
```

### Integration Tests

1. **Tenant Isolation**:
   - Upload docs for tenant A and tenant B
   - Query from tenant A → verify no tenant B docs
   - Query from tenant B → verify no tenant A docs

2. **ACL Groups**:
   - Upload docs with different ACL groups
   - Query from users with different group memberships
   - Verify correct documents are returned

3. **Role Permissions**:
   - Create reader and writer API keys
   - Test that reader cannot upload
   - Test that writer can upload
   - Test that admin can delete

## Configuration

### API Keys File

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

### Environment Variables

```bash
# Authentication
RAG_API_KEYS_FILE=deploy/api_keys.yaml
RAG_AUTH_DISABLED=false  # True for dev only

# CORS (for web UI)
RAG_CORS_ORIGINS="http://localhost:3000,https://acme.com"
```

## Performance

| Operation | Complexity | Notes |
|-----------|------------|-------|
| Key lookup | O(1) | Hash table |
| ACL filter | O(n) | n = number of documents |
| Total | O(n) | Linear scan |

### Optimization

1. **Pre-filter IDs**: Get accessible doc IDs first, then search
2. **Index ACL groups**: Store in vector store metadata
3. **Cache filters**: Cache common ACL filter combinations

## Summary

| Feature | Implementation |
|---------|----------------|
| **Tenant** | `tenant_id` on documents/principals |
| **ACL Groups** | `acl_groups` list on documents |
| **Search Filter** | `SearchFilter` with tenant_id + groups |
| **Key Store** | SHA-256 hashed API keys |
| **Pre-filtering** | Filter applied before vector/BM25 search |

**Pro Tip**: Access control should be enforced at the data layer, not just the API layer. This prevents accidental data leaks through bugs or misconfigurations.