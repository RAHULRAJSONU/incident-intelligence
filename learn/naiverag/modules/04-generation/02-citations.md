# Citation Mapping

## Overview

NaiveRAG implements inline citations using `[n]` markers in the response, with clickable links to source documents. This provides transparency and allows users to verify answers.

## Citation Format

### Inline Markers

```
User: "What is the refund policy?"

Assistant: The refund policy allows returns within 30 days of purchase. 
Items must be in original condition with tags attached [1]. 
Digital items are not eligible for refund [2].
```

### Source Cards

Each citation links to a source card:

```
[1] "Refund Policy" - policy.pdf
Page 3: "You may return most items within 30 days of purchase for a full refund. 
         Items must be in original condition with tags attached."

[2] "Digital Products" - terms.html
Section: "Digital Goods"
"Digital downloads and software are not eligible for refund once activated."
```

## Implementation

### Citation Model

```python
class Citation(BaseModel):
    index: int                    # [1], [2], etc.
    chunk_id: str
    doc_id: str
    title: str
    source: str
    page: int | None = None
    cited_text: str | None = None  # The text that was cited
```

### Citation Mapping Process

```python
class RAGService:
    def _build_citations(self, results: list[ScoredChunk]) -> list[Citation]:
        """Create citations from retrieval results."""
        citations = []
        for i, sc in enumerate(results, start=1):
            md = sc.chunk.metadata
            citations.append(Citation(
                index=i,
                chunk_id=sc.chunk.chunk_id,
                doc_id=sc.chunk.doc_id,
                title=md.get("title") or sc.chunk.doc_id,
                source=md.get("source") or "",
                page=md.get("page"),
                cited_text=sc.chunk.text[:200],  # First 200 chars
            ))
        return citations
```

### Citation Extraction from LLM Output

```python
def extract_citations(text: str) -> set[int]:
    """Extract citation indices from text like [1], [2]."""
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}
```

### Mapping Citations to Sources

```python
def _map_citations_to_sources(
    text: str,
    citations: list[Citation]
) -> list[Citation]:
    """Update citations with cited_text based on what appears in response."""
    
    cited_indices = extract_citations(text)
    
    return [
        Citation(
            **c.model_dump(),
            cited_text=c.cited_text if c.index in cited_indices else None
        )
        for c in citations
    ]
```

## Integration in Generation

### In the Stream Method

```python
async def stream(self, query: str, principal: Principal, ...):
    # ... retrieval ...
    
    plan, results = await self.retrieve(...)
    sources = [self._citation(i, sc) for i, sc in enumerate(results, start=1)]
    
    # ... stream answer ...
    
    text = "".join(parts)
    
    # Extract cited indices
    cited_idx = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    
    # Filter citations to only cited ones
    citations = [s for s in sources if s.index in cited_idx]
    
    answer = Answer(
        answer=text, 
        citations=citations, 
        grounded=bool(citations) or not plan.needs_retrieval,
        # ...
    )
```

### Full Flow

```
Query → Retrieval
    ↓
[ScoredChunk 1, ScoredChunk 2, ScoredChunk 3]
    ↓
Build citations: [Citation(index=1), Citation(index=2), Citation(index=3)]
    ↓
LLM generates: "The policy is 30 days [1]. Digital items excluded [2]."
    ↓
Extract cited indices: {1, 2}
    ↓
Filter citations: [Citation(index=1), Citation(index=2)]
    ↓
Final Answer {answer: "...", citations: [...]}
```

## Web UI Integration

### Frontend Citation Handling

```javascript
// Render answer with clickable citations
function renderAnswer(text, sources) {
    // Find all [n] markers
    const parts = text.split(/(\[\d+\])/g);
    
    return parts.map((part, i) => {
        const match = part.match(/\[(\d+)\]/);
        if (match) {
            const idx = parseInt(match[1]);
            const source = sources[idx - 1]; // 0-indexed
            
            return (
                <a href={`#source-${idx}`} className="citation">
                    {part}
                </a>
            );
        }
        return part;
    });
}

// Render source cards
function renderSources(sources) {
    return sources.map((source, i) => (
        <div id={`source-${i+1}`} className="source-card">
            <h4>[{i+1}] {source.title}</h4>
            <p>{source.source}</p>
            {source.page && <span>Page {source.page}</span>}
            <p className="cited-text">{source.cited_text}</p>
        </div>
    ));
}
```

### Source Card Display

```html
<div class="source-card" id="source-1">
    <h4>[1] Employee Handbook.pdf</h4>
    <p>/docs/policy/handbook.pdf</p>
    <span>Page 15</span>
    <p class="cited-text">
        Employees are entitled to 15 days of annual leave per year. 
        Unused leave can be carried over for up to 6 months.
    </p>
</div>
```

## Citation Validation

### Grounded Check

```python
class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool  # True if answer is supported by citations
    
    def is_grounded(self) -> bool:
        """Is the answer grounded in the provided documents?"""
        if not self.citations:
            return False
        
        # Check if answer text contains citations
        cited_indices = {c.index for c in self.citations}
        cited_text = extract_citations(self.answer)
        
        return cited_indices == cited_text
```

### Refusal Detection

```python
# If LLM refuses or says "not found", don't show citations
refusal_phrases = [
    "couldn't find",
    "not in the documents",
    "no relevant information",
    "I don't have enough information",
]

if any(phrase in answer.answer.lower() for phrase in refusal_phrases):
    return Answer(
        answer=answer.answer,
        citations=[],
        grounded=False,  # Not grounded - no valid citations
    )
```

## Citation Statistics

### Metrics

```python
def citation_metrics(citations: list[Citation], answer: str) -> dict:
    """Compute citation statistics."""
    
    cited_count = len(citations)
    total_sources = len(set(c.doc_id for c in citations))
    
    # Extract citation indices from answer
    answer_indices = extract_citations(answer)
    cited_ratio = len(answer_indices) / max(1, total_sources)
    
    # Average citation length
    avg_cited_text = np.mean([len(c.cited_text or "") for c in citations])
    
    return {
        "cited_sources": cited_count,
        "unique_sources": total_sources,
        "cited_ratio": cited_ratio,
        "avg_cited_length": avg_cited_text,
    }
```

### Example Output

```json
{
    "cited_sources": 2,
    "unique_sources": 1,
    "cited_ratio": 0.5,
    "avg_cited_length": 142.5
}
```

## Edge Cases

### 1. No Citations in Answer

```python
# If LLM doesn't cite sources (e.g., "I don't know")
if not extract_citations(answer.answer):
    return Answer(
        answer=answer.answer,
        citations=[],
        grounded=False,
    )
```

### 2. Invalid Citation Index

```python
# If answer has [99] but only 3 sources
cited_indices = extract_citations(answer.answer)
valid_indices = {c.index for c in citations}

if cited_indices - valid_indices:
    # Warn or ignore invalid citations
    logging.warning(f"Invalid citation indices: {cited_indices - valid_indices}")
```

### 3. Empty Citations

```python
# If retrieval returned nothing
if not results:
    return Answer(
        answer=NO_ANSWER,
        citations=[],
        grounded=False,
    )
```

## Testing

### Unit Tests

```python
def test_citation_extraction():
    text = "The policy is 30 days [1]. Digital items excluded [2]."
    indices = extract_citations(text)
    assert indices == {1, 2}

def test_citation_mapping():
    sources = [
        ScoredChunk(chunk=Chunk(chunk_id="c1"), score=0.9),
        ScoredChunk(chunk=Chunk(chunk_id="c2"), score=0.8),
    ]
    
    citations = service._build_citations(sources)
    assert len(citations) == 2
    assert citations[0].index == 1
    assert citations[1].index == 2

def test_grounded_answer():
    answer = Answer(
        answer="The policy is 30 days [1].",
        citations=[Citation(index=1, ...)],
        grounded=True,
    )
    assert answer.is_grounded()

def test_ungrounded_answer():
    answer = Answer(
        answer="I don't know the answer.",
        citations=[],
        grounded=False,
    )
    assert not answer.is_grounded()
```

## Best Practices

### 1. Always Map Citations

Even if the LLM doesn't use citations, track which sources were available:

```python
# Log citation statistics
metrics = citation_metrics(citations, answer.answer)
log_event("citation_stats", **metrics)
```

### 2. Validate Citation Indices

```python
# Ensure all cited indices exist
for citation in citations:
    assert citation.index <= len(citations), \
        f"Invalid citation index: {citation.index}"
```

### 3. Handle Multi-Document Citations

```python
# If same document cited multiple times
unique_docs = set(c.doc_id for c in citations)
if len(unique_docs) < len(citations):
    log_event("duplicate_doc_citation", 
              total=len(citations), unique=len(unique_docs))
```

### 4. UI Considerations

- Show source cards in a sidebar
- Highlight cited text in source cards
- Allow expanding/collapsing sources
- Provide PDF links where available

## Performance

| Operation | Complexity | Notes |
|-----------|------------|-------|
| Extract citations | O(n) | Regex scan |
| Build citations | O(n) | One pass |
| Total | O(n) | Negligible |

## Summary

| Feature | Implementation |
|---------|----------------|
| **Format** | `[n]` markers in text |
| **Mapping** | Index → ScoredChunk → Citation |
| **Validation** | Check indices exist |
| **Grounding** | Must have citations to be grounded |

**Pro Tip**: Citations are crucial for trust and transparency. Always include them in production, and make them clickable in the UI.