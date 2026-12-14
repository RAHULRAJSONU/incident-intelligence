"""
NaiveRAG Practical Lab 03 — Text Cleaning & PII Redaction (Runnable)
====================================================================
Runnable companion to 03-cleaning-PII-lab.md (offline, zero extra packages).

Subgoals:
  1. Normalize whitespace & strip divider boilerplate
  2. Redact email addresses, phone numbers, credit cards & SSNs before indexing
  3. Verify redacted output with deterministic assertions

Run: uv run python learn/naiverag/practical/lab03_cleaning_pii.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from learn._common import print_primm_header

MESSY_SAMPLE = """\
THIS IS A TEST DOCUMENT. IT HAS EXCESSIVE WHITESPACE.

And some PII: contact john.doe@example.com or call 555-123-4567.
Credit card: 4111-1111-1111-1111. SSN: 123-45-6789.

---------------------------------------
(Header boilerplate)
Company Confidential | Internal Use Only
---------------------------------------

MAIN CONTENT:
We offer a 30-day money-back guarantee.
Email support@example.com for help.
"""


def clean_naive(text: str) -> str:
    """Collapse repeated whitespace and strip ASCII rule dividers."""
    text = re.sub(r"[-=]{3,}", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def redact_pii(text: str) -> str:
    """Redact emails, phone numbers, credit-card numbers, and SSNs."""
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", text)
    text = re.sub(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "[CARD]", text)
    text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]", text)
    text = re.sub(r"\b\d{3}-\d{3}-\d{4}\b", "[PHONE]", text)
    return text


def run_lab() -> None:
    cleaned = clean_naive(MESSY_SAMPLE)
    redacted = redact_pii(cleaned)
    print(f"Original length: {len(MESSY_SAMPLE)} -> Cleaned+Redacted length: {len(redacted)}")
    print("Output preview:", redacted)

    assert "john.doe@example.com" not in redacted
    assert "4111-1111-1111-1111" not in redacted
    assert "123-45-6789" not in redacted
    assert "555-123-4567" not in redacted
    assert "30-day money-back guarantee" in redacted
    print("\n[PASS] All PII redacted while preserving main policy content.")


if __name__ == "__main__":
    print_primm_header(
        title="NaiveRAG Lab 03 — Cleaning & PII Redaction",
        subgoals=[
            "Strip noisy separators and normalize whitespace",
            "Mask PII tokens cleanly prior to chunking & embedding",
            "Verify main domain semantics remain intact",
        ],
        predict_questions=[
            "Why should credit-card (16 digits) and SSN regexes run in specific order or with strict boundaries?",
            "Why redact BEFORE chunking + embedding rather than only masking final LLM outputs?",
        ],
    )
    run_lab()
