# Practical Lab 1: Document Loaders

> **Goal**: See how NaiveRAG loaders preserve structure, and why it matters.

---

## Step 0: Setup

```bash
# In learn/naiverag/practical/
mkdir -p data
```

Create sample files:

```bash
# data/sample.md
# Product Policy

## Refunds
We offer 30-day refunds. Items must be unused.

## Exchanges
Same window as refunds. Contact support@example.com.

## Shipping
Free over $50. 3-5 business days.
```

```bash
# data/sample.json
[
  {"question": "What is your refund policy?", "answer": "30 days, unused items"},
  {"question": "Do you ship internationally?", "answer": "Yes, 40+ countries"}
]
```

---

## Step 1: Use the Real Loaders

```python
# test_loaders.py
import sys
sys.path.insert(0, "..")  # Add naiverag root

from rag.ingestion.loaders import load_bytes

# Test Markdown
with open("data/sample.md", "rb") as f:
    title, mime, sections = load_bytes(f.read(), "sample.md")

print(f"Title: {title}")
for s in sections:
    print(f"  Page {s.page}, path={s.heading_path}, kind={s.kind}")
    print(f"  Text: {s.text[:50]}...")
```

Run:
```bash
python test_loaders.py
```

**Observation**:
- What does `heading_path` look like? Why is it useful for retrieval?

---

## Step 2: Test All Formats

```python
formats = [
    ("data/sample.md", "text/markdown"),
    ("data/sample.json", "application/json"),
]

for path, expected_type in formats:
    with open(path, "rb") as f:
        title, mime, sections = load_bytes(f.read(), path)
        print(f"\n{path} -> {mime}")
        print(f"Sections: {len(sections)}")
```

---

## Step 3: Edge Cases

### Empty File

```python
from pathlib import Path
Path("data/empty.md").write_text("")

with open("data/empty.md", "rb") as f:
    title, mime, sections = load_bytes(f.read(), "empty.md")
    print(f"Sections from empty: {len(sections)}")
```

### Malformed JSON

```python
Path("data/bad.json").write_text('{invalid json}')

try:
    with open("data/bad.json", "rb") as f:
        load_bytes(f.read(), "bad.json")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
```

---

## Try This Exercises

1. **Add a CSV loader test**: Create `data/orders.csv` and inspect sections.

2. **Compare loaders**: Load `sample.md` → chunk → embed. What’s different vs plain text?

3. **Structure-aware chunking**: Why should tables be `kind="table"`?

4. **Extension point**: How would you add `.rst` (reStructuredText) support?

---

## Next

Go to `../modules/02-ingestion/02-cleaning.md` for text cleanup and PII redaction.
