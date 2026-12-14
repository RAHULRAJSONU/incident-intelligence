"""
NaiveRAG Practical Lab 04 — Chunking Strategies (Runnable)
===========================================================
Runnable companion to 04-chunking-lab.md comparing Recursive,
MarkdownHeader, and sentence-boundary chunkers offline.

Run: uv run python learn/naiverag/practical/lab04_chunking.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from learn._common import print_primm_header

SAMPLE_DOC = """\
1. Introduction
   Large Language Models (LLMs) have transformed AI. They can write code, analyze data, and more.

2. RAG Basics
   Retrieval-Augmented Generation combines retrieval with generation. It retrieves relevant docs then generates answers.

3. Chunking
   Chunking splits long texts. Too large -> LLM context overflow. Too small -> lose context.

4. Techniques
   - Recursive: Split on paragraphs, then sentences, then chars.
   - Markdown: Aware of headings and code blocks.
   - Sentence: Split on sentence boundaries only.
"""

SAMPLE_MD = """\
# Return Policy
## Standard Items
We offer a 30-day money-back guarantee on unused items.

## Digital Downloads
Digital products are non-refundable once downloaded.
"""


def run_lab() -> None:
    recursive = RecursiveCharacterTextSplitter(
        chunk_size=140,
        chunk_overlap=25,
        separators=["\n\n", "\n", " ", ""],
    )
    rec_chunks = recursive.split_text(SAMPLE_DOC)
    print(f"Recursive chunks ({len(rec_chunks)}):")
    for idx, ch in enumerate(rec_chunks):
        print(f"  [{idx}] ({len(ch)} chars) {ch[:55].replace(chr(10), ' ')}...")

    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "Header 1"), ("##", "Header 2")])
    md_chunks = md_splitter.split_text(SAMPLE_MD)
    print(f"\nMarkdown-header chunks ({len(md_chunks)}):")
    for doc in md_chunks:
        print(f"  meta={doc.metadata} text={doc.page_content!r}")

    sent_splitter = CharacterTextSplitter(chunk_size=150, chunk_overlap=20, separator=".", is_separator_regex=False)
    sent_chunks = sent_splitter.split_text(SAMPLE_DOC)
    print(f"\nSentence chunks: {len(sent_chunks)}")

    assert len(rec_chunks) >= 3
    assert all(len(c) <= 140 for c in rec_chunks)
    assert md_chunks[0].metadata == {"Header 1": "Return Policy", "Header 2": "Standard Items"}
    print("\n[PASS] Chunk sizes & Markdown section metadata verified.")


if __name__ == "__main__":
    print_primm_header(
        title="NaiveRAG Lab 04 — Chunking Strategies",
        subgoals=[
            "Split structured prose cleanly using RecursiveCharacterTextSplitter",
            "Attach section headings as metadata with MarkdownHeaderTextSplitter",
            "Contrast chunk bounds vs context preservation",
        ],
        predict_questions=[
            "Why does RecursiveCharacterTextSplitter try '\\n\\n' before ' ' when splitting?",
            "How does Header metadata prevent 'Standard Items' chunks from colliding with 'Digital Downloads'?",
        ],
    )
    run_lab()
