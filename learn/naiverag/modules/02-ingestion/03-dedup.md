# Deduplication

## Overview

Deduplication prevents redundant documents from polluting the index. NaiveRAG implements two strategies:

1. **Exact Deduplication**: Identical content (same hash)
2. **Near-Duplicate Detection**: Similar content (shingle Jaccard)

## 🧪 Practical Lab: Deduplication

### Mini-Project: Build an Exact Deduplicator

**Goal**: Create a document deduplicator using content hashes.

**Steps**:

1. Build `doc_id_for(tenant_id, source)` for deterministic IDs
2. Implement `raw_hash(item)` that includes content + ACL + metadata
3. Store hashes in a dict: `{hash: doc_id}`
4. Skip documents if hash already exists

**Test Cases**:
```python
# Same file, same source → should dedup
doc1 = {"source": "policy.pdf", "content": "...", "acl": ["public"]}
doc2 = {"source": "policy.pdf", "content": "...", "acl": ["public"]}
assert raw_hash(doc1) == raw_hash(doc2)

# Same content, different ACL → NOT dedup (different ACL = different doc)
doc3 = {"source": "policy.pdf", "content": "...", "acl": ["hr"]}
assert raw_hash(doc1) != raw_hash(doc3)
```

---

### Exercise 1: Near-Duplicate with Shingles

**Goal**: Implement shingle-based similarity.

**Steps**:
1. Tokenize text into words: `re.findall(r"\w+", text.lower())`
2. Create 4-grams: `["the", "quick", "brown", "fox"] → {"the_quick_brown_fox"}`
3. Compute Jaccard similarity: `|A ∩ B| / |A ∪ B|`

**Test**: 
```python
doc1 = "The quick brown fox jumps over the lazy dog."
doc2 = "The quick brown fox jumps over the lazy cat."  # 1 word different
assert jaccard(shingles(doc1), shingles(doc2)) >= 0.90
```

---

### Exercise 2: Threshold Tuning

**Try**: Test near-duplicate detection at different thresholds.

| Threshold | Results |
|-----------|---------|
| 1.0 | Only exact duplicates (disable near-dup) |
| 0.95 | Catch versions (default) |
| 0.80 | More false positives |
| 0.50 | Experimental (many matches) |

**Task**: Upload 3 versions of a document (v1, v2, v3 with 5% changes each). At what threshold does v1/v3 get flagged?

---

### Debugging Tips

- **Hash collisions**: Use `sha256` (not `md5` or `crc32`) for production
- **Memory**: For large corpora, use MinHash or LSH instead of shingles
- **Edge case**: Empty documents → skip with `UnsupportedFormat` error

## Exact Deduplication

### Hash-Based Detection

Each document is assigned a deterministic ID:

```python
def doc_id_for(tenant_id: str, source: str) -> str:
    return sha256(f"{tenant_id}::{source}")[:24]
```

**Key insight**: Content hash includes:
- Document text
- ACL groups (`acl_groups`)
- Metadata (`metadata`)

```python
def raw_hash(item: SourceItem) -> str:
    return sha256(
        item.data + 
        repr((sorted(item.acl_groups), sorted(item.metadata.items()), item.title))
        .encode()
    )
```

### Implementation

```python
# In IngestionPipeline.run()
for it, doc, chunks, pii in prepared:
    # Check for exact duplicate within tenant
    dup = reg.find_by_hash(doc.tenant_id, doc.content_hash)
    if dup and dup["doc_id"] != doc.doc_id:
        report.skipped_duplicate += 1
        INGEST_DOCS.labels(status="duplicate").inc()
        continue
```

### When Exact Deduplication Triggers

1. **Same file, same source**: Re-uploading identical document
2. **Same content, different source**: e.g., symlinked files
3. **Content + metadata identical**: Even if filename differs

### Benefits

- Zero false positives
- Deterministic (re-runs converge)
- Fast (hash comparison)

## Near-Duplicate Detection

### Shingle-Based Similarity

**Shingles** are contiguous subsequences of tokens:

```python
def shingles(text: str, n: int = 4) -> set[int]:
    """Create n-gram hashes for a document."""
    words = re.findall(r"\w+", text.lower())
    return {zlib.crc32(" ".join(words[i:i+n]).encode()) for i in range(len(words)-n+1)}
```

### Jaccard Similarity

Measures overlap between two shingle sets:

```python
def jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
```

### Implementation in Pipeline

```python
# In IngestionPipeline.run()
recent_shingles: list[tuple[str, set[int]]] = []

for it, doc, chunks, pii in prepared:
    # Check near-duplicates within this batch
    if self.s.near_dup_threshold < 1.0:
        sh = shingles(doc.full_text)
        if any(jaccard(sh, o) >= self.s.near_dup_threshold 
               for _, o in recent_shingles):
            report.skipped_duplicate += 1
            INGEST_DOCS.labels(status="near_duplicate").inc()
            continue
        recent_shingles.append((doc.doc_id, sh))
```

### When Near-Duplicate Detection Triggers

1. **Versioned documents**: `policy_v1.pdf` vs `policy_v2.pdf` (95% identical)
2. **Template documents**: Same structure, different values
3. **Minor edits**: Typos fixed, formatting changed

### Example

```python
doc1 = "The quick brown fox jumps over the lazy dog."
doc2 = "The quick brown fox jumps over the lazy cat."  # 1 word changed

shingles1 = {"the_quick_brown_fox", "quick_brown_fox_jumps", ...}
shingles2 = {"the_quick_brown_fox", "quick_brown_fox_jumps", ...}

jaccard(shingles1, shingles2) = 0.95  # 95% identical shingles
```

## Configuration

```python
# rag/config.py
near_dup_threshold: float = 0.95  # RAG_NEAR_DUP_THRESHOLD
```

### Threshold Guide

| Threshold | Use Case | Notes |
|-----------|----------|-------|
| 1.0 | Disable near-dup | Only exact duplicates |
| 0.95 | Most documents | Default, catches versions |
| 0.80 | Very similar docs | Higher false positive risk |
| 0.50 | Experimental | Many false positives |

## Handling Near-Duplicates

### Strategy: Keep Latest

If near-duplicate detected:
- Skip the new document
- Keep the existing version in index
- (Optional) Mark for review

### Strategy: Merge

Advanced approach:
- Combine content from both versions
- Create "merged" document
- Track version history

## Performance Impact

| Operation | Complexity | Notes |
|-----------|------------|-------|
| Exact hash | O(1) | After hash computed |
| Shingle creation | O(n) | n = number of tokens |
| Jaccard | O(min(a,b)) | Set intersection |

### Optimizations

1. **Batch processing**: Compute shingles in parallel
2. **Early exit**: Stop comparing if similarity < threshold
3. **Windowing**: Only compare against recent documents

## Testing

### Unit Tests

```python
def test_exact_dedup():
    doc1 = Document(content_hash="abc123", ...)
    doc2 = Document(content_hash="abc123", ...)  # Same hash
    assert doc1.content_hash == doc2.content_hash

def test_near_dedup():
    doc1 = "A B C D E F G H I J"
    doc2 = "A B C D X F G H I J"  # One word different
    
    sh1 = shingles(doc1)
    sh2 = shingles(doc2)
    
    similarity = jaccard(sh1, sh2)
    assert similarity >= 0.90
```

### Integration Tests

1. Upload identical file twice → verify only 1 doc indexed
2. Upload near-duplicate → verify skip with `skipped_duplicate` counter
3. Verify embedding cache still works after dedup

## Edge Cases

### 1. Empty Documents

```python
if not text.strip():
    raise UnsupportedFormat("no extractable text")
```

### 2. Very Short Documents

```python
# Skip if token count < min_chunk_tokens
if tc < cfg.min_chunk_tokens:
    merge_into_previous or skip
```

### 3. Same Source, Different Metadata

Content hash includes metadata, so:
- `file.pdf` with `metadata={"version": "1"}` ≠ 
- `file.pdf` with `metadata={"version": "2"}`

This allows version tracking when needed.

## Advanced Approaches

### Fingerprinting

For very large corpora:

```python
def minhash(doc_shingles: set[int], num_hashes: int = 128):
    """Create compact document fingerprint."""
    # Use multiple hash functions to create signature
    pass
```

### Locality-Sensitive Hashing (LSH)

```python
# Group similar docs into buckets
# Only compare within buckets
```

### Semantic Similarity

For semantic (not lexical) near-duplicates:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
similarity = cosine_similarity(
    model.encode(doc1), 
    model.encode(doc2)
)
```

**Trade-off**: More accurate but slower and requires model.

## Summary

| Type | Detection | When to Use |
|------|-----------|-------------|
| Exact | Content hash | Always enable, zero false positives |
| Near-Duplicate | Shingle Jaccard | When versioned documents exist |

**Recommendation**: 
- Keep exact deduplication always on
- Set near-dup threshold based on document type (higher for code, lower for natural language)