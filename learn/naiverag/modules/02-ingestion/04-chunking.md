# Chunking Strategies

## Overview

Chunking splits documents into token-bounded units for retrieval. NaiveRAG implements three strategies:

1. **Recursive**: Split on paragraph → line → sentence → word
2. **Markdown**: Structure-aware (never merge across headings)
3. **Sentence**: Pack whole sentences only

## 🧪 Practical Lab: Chunking

### Mini-Project: Build Your Own Chunker

**Goal**: Implement a recursive chunker that respects paragraph boundaries.

**Steps**:

1. Start with text: `"A\n\nB\nC\nD\n\nE"` (3 paragraphs)
2. Split on `\n\n` → paragraphs
3. Split paragraphs on `\n` if too long
4. Pack with overlap (e.g., 64 tokens)

**Test**:
```python
text = "A\n\nB\nC\nD\n\nE"
chunks = chunk_recursive(text, size=100, overlap=20)
assert "A" in chunks[0]
assert "B" in chunks[0] and "C" in chunks[1]  # Overlap
```

---

### Exercise 1: Markdown-Aware Chunking

**Goal**: Never merge content across different heading levels.

**Try**: Parse markdown headings (`# Section`, `## Subsection`), group sections, then chunk each group separately.

**Test**:
```markdown
# Main

## Sec 1
Content 1

## Sec 2
Content 2
```
Expected: Chunk 1 = "Sec 1" content, Chunk 2 = "Sec 2" content (no merge)

---

### Exercise 2: Token Budget Calculator

**Goal**: Account for headers in chunk size.

**Formula**: `size = chunk_size - header_budget - buffer`

**Try**: With `chunk_size=512`, heading="Policy > Refunds" (≈10 tokens), header buffer=16:
- `header_budget = 10 + 16 = 26`
- `effective_size = 512 - 26 = 486`

**Task**: Calculate effective size for headings "Technical Specs > Hardware > GPU" (≈15 tokens)

---

### Exercise 3: Edge Cases

**Try**:
1. **Very short doc** (5 tokens): Should it be skipped or merged?
2. **Single long sentence** (1000 tokens): How would you split it?
3. **Empty section**: Should you keep or skip?

---

### Debugging Tips

- **Count tokens**: Use `tiktoken` (not character count) for accuracy
- **Overlap too high**: >40% redundancy; <10% context loss
- **Tables**: Keep whole tables in one chunk (`kind="table"`)

## Chunker Configuration

```python
@dataclass
class ChunkerConfig:
    strategy: str = "recursive"       # "recursive" | "markdown" | "sentence"
    chunk_size: int = 512             # tokens
    chunk_overlap: int = 64           # tokens
    min_chunk_tokens: int = 20        # minimum size
```

## Strategy 1: Recursive

### Algorithm

```python
def _recursive_split(text: str, size: int, seps: list[str]) -> list[str]:
    """Split on separators until each piece fits chunk_size."""
    if count_tokens(text) <= size:
        return [text]
    
    sep, rest = seps[0], seps[1:]
    parts = [p for p in _split_on(text, sep) if p.strip()]
    
    if len(parts) <= 1:
        return _recursive_split(text, size, rest)
    
    out = []
    for p in parts:
        out.extend(_recursive_split(p, size, rest) if count_tokens(p) > size else [p])
    return out
```

### Separators Hierarchy

```python
_SEPARATORS = ["\n\n", "\n", "__SENT__", " "]

# 1. Paragraph break (\n\n)
# 2. Line break (\n)
# 3. Sentence boundary (sentence split regex)
# 4. Word boundary (space)
```

### Example

```python
text = """The quick brown fox.
It jumps over the lazy dog.

The fox is clever."""

# Step 1: Split on \n\n
parts = [
    "The quick brown fox.\nIt jumps over the lazy dog.",
    "The fox is clever."
]

# Step 2: Split first part on \n
parts = [
    "The quick brown fox.",
    "It jumps over the lazy dog.",
    "The fox is clever."
]

# Step 3: Pack with overlap
chunks = [
    "The quick brown fox.\nIt jumps over the lazy",
    "over the lazy dog.\nThe fox is clever."
]
```

### When to Use

- **Use for**: General documents (reports, articles)
- **Avoid for**: Structured documents where headings matter

## Strategy 2: Markdown

Structure-aware version of recursive chunking.

### Key Difference

**Never merge content across different heading levels**:

```python
def _section_groups(doc: Document, strategy: str) -> list[list[Section]]:
    if strategy == "markdown":
        groups = []
        for s in doc.sections:
            if groups and groups[-1][-1].heading_path == s.heading_path:
                groups[-1].append(s)
            else:
                groups.append([s])
        return groups
    # recursive / sentence: other logic
```

### Example

```markdown
# Main Title

## Section 1

Content for section 1...

## Section 2

Content for section 2...
```

**Markdown chunking** keeps sections separate:
- Chunk 1: `## Section 1` content
- Chunk 2: `## Section 2` content

**Recursive chunking** might merge across sections if space permits.

### When to Use

- **Use for**: Markdown documentation, technical specs
- **Avoid for**: Plain text without headings

## Strategy 3: Sentence

### Algorithm

```python
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

def chunk_sentence(text: str, size: int) -> list[str]:
    # Split on sentence boundaries first
    sentences = _SENT_SPLIT.split(text)
    
    # Then apply recursive splitting to long sentences
    pieces = []
    for s in sentences:
        pieces.extend(_recursive_split(s, size, _SEPARATORS[1:]))
    
    # Pack without overlap (sentences stay whole)
    return _pack(pieces, size, overlap=0)
```

### Example

```python
text = "The fox is quick. The dog is lazy. The cat sleeps."

# Split into sentences
sentences = [
    "The fox is quick.",
    "The dog is lazy.",
    "The cat sleeps."
]

# Pack into chunks (no overlap)
chunks = [
    "The fox is quick. The dog is lazy.",
    "The cat sleeps."
]
```

### When to Use

- **Use for**: FAQs, legal documents, contracts
- **Avoid for**: Narrative text where context spans sentences

## Table Handling

Tables are treated specially to avoid splitting:

```python
elif head.kind == "table":
    # tables: split by rows, repeat nothing, no overlap
    packed = _pack(text.split("\n"), size, 0)
```

**Why**:
- Tables lose meaning if split
- Rows can be packed tightly
- Zero overlap maintains data integrity

## Packing with Overlap

### Algorithm

```python
def _pack(pieces: list[str], size: int, overlap: int, joiner: str = "\n") -> list[str]:
    """Greedy packing with token overlap between consecutive chunks."""
    chunks = []
    cur = []  # [(piece, token_count), ...]
    cur_tokens = 0
    
    for piece in pieces:
        t = count_tokens(piece)
        
        if cur and cur_tokens + t > size:
            chunks.append(joiner.join(p for p, _ in cur))
            
            # Carry over trailing pieces as overlap
            carry = []
            carried = 0
            for p, pt in reversed(cur):
                if carried + pt > overlap:
                    break
                carry.insert(0, (p, pt))
                carried += pt
            
            cur, cur_tokens = carry, carried
        
        cur.append((piece, t))
        cur_tokens += t
    
    if cur:
        chunks.append(joiner.join(p for p, _ in cur))
    
    return chunks
```

### Visual Example

```
pieces = [A, B, C, D, E, F]  # A-F are token sequences
size = 500 tokens
overlap = 64 tokens

Initial packing:
[A(200), B(150)] = 350 tokens
[A, B, C(300)] = 650 > 500 → CHUNk 1 = "A\nB"

Carry over:
[B, C] = 150 + 300 = 450 ≤ 500
[B, C, D(100)] = 550 > 500 → CHUNK 2 = "B\nC"

Carry over:
[C, D] = 300 + 100 = 400
[C, D, E(200)] = 600 > 500 → CHUNK 3 = "C\nD"

Final:
CHUNK 1: A\nB
CHUNK 2: B\nC
CHUNK 3: C\nD
CHUNK 4: D\nE\nF

Overlap: B, C, D (each appears in 2 chunks)
```

## Chunk Metadata

Each chunk carries structure information:

```python
Chunk {
    chunk_id: str
    doc_id: str
    text: str                           # shown to LLM
    embed_text: str                     # text that is embedded (may include headers)
    ordinal: int                        # position in document
    token_count: int
    tenant_id: str
    acl_groups: [str]
    metadata: {
        title: str,
        source: str,
        page: int | None,
        section: str | None,            # "Section 1 > Subsection A"
        kind: str,                      # "text" | "table"
    }
}
```

### Context Header

For embedding, a context header is prepended:

```python
header = f"Document: {doc.title}"
if heading:
    header += f"\nSection: {heading}"

chunk.embed_text = f"{header}\n\n{chunk.text}"
```

**Why**:
- Provides context for embedding
- Improves retrieval relevance
- LLM sees structure without cluttering final context

## Token Counting

```python
def count_tokens(text: str) -> int:
    # Use tiktoken or similar
    enc = tiktoken.encoding_for_model("gpt-4")
    return len(enc.encode(text))
```

### Token Budget Calculation

```python
header_budget = count_tokens(heading) + 16  # 16 = buffer for header
size = max(64, cfg.chunk_size - header_budget)
```

## Tail Merging

Small trailing chunks are merged into previous chunk:

```python
if tc < cfg.min_chunk_tokens and chunks and chunks[-1].doc_id == doc.doc_id:
    prev = chunks[-1]
    prev.text = prev.text + "\n" + body
    prev.token_count += tc
    prev.embed_text = None  # Recalculate later
    continue
```

**Why**:
- Avoid tiny, meaningless chunks
- Improves retrieval quality

## Configuration

```python
# rag/config.py
chunk_strategy: Literal["recursive", "markdown", "sentence"] = "recursive"
chunk_size: int = 512          # tokens
chunk_overlap: int = 64        # tokens
min_chunk_tokens: int = 20
```

## Performance Impact

| Operation | Complexity | Notes |
|-----------|------------|-------|
| Token counting | O(n) | Can be cached |
| Splitting | O(n) | Recursive depth varies |
| Packing | O(n) | Single pass |

## Best Practices

### 1. Chunk Size Guide

| Document Type | Chunk Size | Notes |
|---------------|------------|-------|
| General text | 512 | Balanced for most models |
| Code | 256 | Precision matters more |
| Legal/FAQ | 1024 | Full sentences important |
| Chat history | 256 | Short context needed |

### 2. Overlap Guidelines

- **Standard**: 10-20% of chunk size
- **High context needed**: 25-30%
- **Avoid**: <10% (context loss) or >40% (redundancy)

### 3. Strategy Selection

| Document | Recommended Strategy |
|----------|---------------------|
| Markdown docs | `markdown` |
| PDF (structured) | `recursive` |
| FAQ/Contracts | `sentence` |
| Code | `recursive` (smaller size) |

## Testing

### Unit Tests

```python
def test_recursive_chunking():
    text = "A\n\nB\nC\nD\n\nE"  # 3 paragraphs
    chunks = _recursive_split(text, size=100)
    assert len(chunks) >= 1

def test_markdown_sections():
    # Test that sections aren't merged
    pass

def test_table_no_split():
    table_text = "Col1 | Col2\nA | B\nC | D"
    chunks = _pack(table_text.split("\n"), size=100, overlap=0)
    assert len(chunks) == 1  # Whole table in one chunk
```

### Integration Tests

1. Chunk document with known structure
2. Verify chunk boundaries respect headings (markdown)
3. Verify table chunks aren't split
4. Verify overlap is correctly applied

## Summary

| Strategy | Key Feature | Use Case |
|----------|-------------|----------|
| Recursive | Flexible splitting | General purpose |
| Markdown | Section-aware | Technical docs |
| Sentence | Whole sentences | Legal/FAQ |

**Pro Tip**: Test chunking on your actual documents and tune parameters based on retrieval quality.