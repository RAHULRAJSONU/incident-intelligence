# Practical Lab 2: Cleaning & PII Redaction

> **Goal**: See why cleaning matters and how PII redaction works.

---

## Step 0: Create a Messy Document

```bash
# data/messy.txt
THIS IS A TEST DOCUMENT. IT HAS EXCESSIVE WHITESPACE.

And some PII: contact john.doe@example.com or call 555-123-4567.
Credit card: 4111-1111-1111-1111.

---------------------------------------
(Header boilerplate)
Company Confidential | Internal Use Only
---------------------------------------

MAIN CONTENT:
We offer a 30-day money-back guarantee.
Email support@example.com for help.

Footer:
© 2024 Corp. All rights reserved.
Contact us at legal@corp.com.
```

---

## Step 1: Clean Text (Naive)

```python
import re

def clean_naive(text):
    # Remove multiple spaces/newlines
    text = re.sub(r"\s+", " ", text)
    # Remove boilerplate markers
    text = re.sub(r"[-=]{3,}", "", text)
    # Strip leading/trailing
    text = text.strip()
    return text

with open("data/messy.txt", "r") as f:
    messy = f.read()

cleaned = clean_naive(messy)
print("Cleaned length:", len(cleaned))
print("Before:", len(messy), "→ After:", len(cleaned))
```

**Observation**:
- Did you keep the main content intact?

---

## Step 2: PII Redaction (With Presidio)

```bash
pip install presidio-analyzer presidio-anonymizer
```

```python
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()

def redact_pii(text):
    results = analyzer.analyze(text=text, language="en")
    anonymized = anonymizer.anonymize(text=text, analyzer_results=results)
    return anonymized.text

redacted = redact_pii(messy)
print("\nOriginal PII:")
print(messy)
print("\nRedacted:")
print(redacted)
```

**Observation**:
- Did it catch `example.com`? If not, why?

---

## Step 3: Compare in NaiveRAG Context

```python
# Using real cleaning module (if in path)
import sys
sys.path.insert(0, "..")

from rag.ingestion.cleaning import clean_text

# Test with noisy content
test = messy[:200]
cleaned = clean_text(test)
print("NaiveRAG clean result:")
print(cleaned)
```

---

## Try This Exercises

1. **Test edge cases**: Add `SSN: 123-45-6789` to `messy.txt`. Did redaction catch it?

2. **Over-redaction**: What happens if you redact before chunking vs after?

3. **PII types**: Add `routing: 021000021`. Presidio’s regex patterns?

4. **Performance**: Time redaction on 10K docs. Is it worth it?

5. **Custom entity**: Add a `TAX_ID` pattern to Presidio.

---

## Next

Go to `../modules/02-ingestion/03-dedup.md` for deduplication.
