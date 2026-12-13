# Text Cleaning & PII Redaction

## Overview

Cleaning normalizes text and optionally redacts sensitive information before embedding and indexing.

## 🧪 Practical Lab: Text Cleaning & PII Redaction

### Mini-Project: Build a PII Redactor

**Goal**: Create a regex-based PII redactor that handles emails, phones, SSNs, and credit cards.

**Steps**:

1. Define regex patterns for PII types (see `PATTERNS` in the module)
2. Build `redact_pii(text)` function that replaces matches with placeholders
3. Count redactions per type
4. Test on sample documents

**Test Cases**:
```python
# Try these inputs:
"Email john@example.com or call 555-123-4567"
"SSN: 123-45-6789, Card: 4111-1111-1111-1111"
"Contact support@example.com or (555) 123-4567 x100"
```

**Bonus**: Add IP addresses and API keys (`sk-`, `rg_`, etc.)

---

### Exercise 1: De-hyphenation

**Problem**: Text like `multi-\nline` becomes multiline.

**Try**: Write a regex to join words split across line breaks.

**Hint**: `re.sub(r"(\w)-\n(\w)", r"\1\2", text)`

**Test**: `"The quick brown\nfox jumps" → "The quick brown fox jumps"`

---

### Exercise 2: Header/Footer Removal

**Problem**: Pages have repeated headers like "© 2024 Corp" or "Page 1 of 10".

**Try**: Implement `strip_repeated_lines(sections)` to detect and remove lines appearing in >50% of pages.

**Hint**:
1. Count frequency of first/last line across sections
2. Remove top/bottom lines if threshold exceeded

---

### Debugging Tips

- **False positives**: `sk-` in API key pattern might match `sketch`. Add word boundaries.
- **Encoding issues**: Use `.decode("utf-8", errors="replace")` for safe text decoding
- **Performance**: Precompile regex patterns with `re.compile()` for reuse

## Cleaning Pipeline

### 1. Unicode Normalization (NFKC)

```python
def normalize(text: str) -> str:
    """Unicode NFKC normalization."""
    import unicodedata
    return unicodedata.normalize("NFKC", text)
```

**Purpose**:
- Combines compatibility characters (e.g., `ﬁ` → `fi`)
- Ensures consistent representation across documents

### 2. Control Character Removal

Strips non-printable characters:

```python
def strip_control_chars(text: str) -> str:
    return "".join(c for c in text if c.isprintable() or c in ("\n", "\r", "\t"))
```

**Why**:
- Prevents rendering issues
- Avoids embedding anomalies

### 3. De-hyphenation

Rejoins words split across line breaks:

```python
def dehyphenate(text: str) -> str:
    # "multi-\nline" → "multiline"
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)
```

**Example**:
```
The quick brown fox
jumps over the lazy
dog → The quick brown fox jumps over the lazy dog
```

### 4. Whitespace Normalization

```python
def normalize_whitespace(text: str) -> str:
    # Replace multiple spaces/newlines with single space
    return re.sub(r"\s+", " ", text).strip()
```

### 5. Repeated Header/Footer Removal

Removes recurring page headers/footers:

```python
def strip_repeated_lines(sections: list[Section]) -> list[Section]:
    """Detect and remove repeated page headers/footers."""
    # Analyze all sections to find recurring patterns
    # Remove top/bottom lines that appear in most pages
    return cleaned_sections
```

**Approach**:
- Analyze frequency of first/last lines across pages
- Remove lines appearing in >50% of pages
- Preserve section-internal repetition

## PII Redaction

### Pattern-Based Detection

Regex patterns identify sensitive data:

```python
import re

_PATTERNS = {
    "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "phone": r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-.\s]?){3}\d{4}\b",
    "ip_address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "api_key": r"\b(rg|sk|pk|pk_test)_[a-zA-Z0-9]{24,}\b",
}
```

### Redaction Function

```python
def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII with placeholders and count redactions."""
    counts = {k: 0 for k in _PATTERNS}
    
    for pii_type, pattern in _PATTERNS.items():
        matches = re.findall(pattern, text)
        counts[pii_type] = len(matches)
        # Replace with [EMAIL], [PHONE], etc.
        text = re.sub(pattern, f"[{pii_type.upper()}]", text)
    
    return text, counts
```

### Output

```python
# Before
"Contact john@example.com at 555-1234 or call (555) 123-4567"
# After  
"Contact [EMAIL] at [PHONE] or call [PHONE]"
```

## Integration in Pipeline

```python
# In IngestionPipeline._prepare()
sections = strip_repeated_lines(sections)
cleaned: list[Section] = []
for sec in sections:
    text = normalize(sec.text)
    if self.s.redact_pii:
        text, found = redact_pii(text)
        pii += sum(found.values())
    if text:
        cleaned.append(sec.model_copy(update={"text": text}))
```

## Configuration

```python
# rag/config.py
redact_pii: bool = False  # Controlled by RAG_REDACT_PII
```

## Production Alternatives

For more sophisticated PII detection, replace regex with:

### Microsoft Presidio

```python
from presidio_analyzer import AnalyzerEngine

analyzer = AnalyzerEngine()
results = analyzer.analyze(text=text, language="en")
```

### AWS Comprehend

```python
import boto3

comprehend = boto3.client("comprehend")
response = comprehend.detect_pii_entities(Text=text, LanguageCode="en")
```

### Google Cloud DLP

```python
from google.cloud import dlp

dlp_client = dlp_v2.DlpServiceClient()
# Configure inspect config and request
```

## Trade-offs

### Regex vs ML-Based

| Approach | Pros | Cons |
|----------|------|------|
| Regex | Fast, no dependencies, deterministic | Limited patterns, false positives/negatives |
| ML-Based | High accuracy, adaptive | Slower, dependencies, cost |

### When to Use Each

- **Development/Test**: Regex (built-in)
- **Production with strict compliance**: Presidio/Comprehend/DLP
- **Cost-sensitive**: Regex with curated patterns

## Testing

### Unit Tests

```python
def test_pii_redaction():
    text = "Email: john@example.com, SSN: 123-45-6789"
    redacted, counts = redact_pii(text)
    assert "[EMAIL]" in redacted
    assert "[SSN]" in redacted
    assert counts["email"] == 1
    assert counts["ssn"] == 1
```

### Integration Tests

- Sample documents with known PII
- Verify redaction coverage
- Check false positive rates

## Performance Impact

| Operation | Latency | Notes |
|-----------|---------|-------|
| Unicode normalization | Negligible | Single pass |
| Control char removal | Negligible | Per-character |
| De-hyphenation | Low | Regex search |
| PII redaction | Medium | Multiple regex passes |

**Recommendation**: Enable PII redaction only in prod environments requiring compliance.
