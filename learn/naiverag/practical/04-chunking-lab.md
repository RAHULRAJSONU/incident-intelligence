# Practical Lab 3: Chunking Strategies

> **Goal**: Compare chunking methods and understand trade-offs.

---

## Step 0: Sample Document

```bash
# data/docs.txt
1. Introduction
   Large Language Models (LLMs) have transformed AI. They can write code, analyze data, and more.

2. RAG Basics
   Retrieval-Augmented Generation combines retrieval with generation. It retrieves relevant docs then generates answers.

3. Chunking
   Chunking splits long texts. Too large → LLM context overflow. Too small → lose context.

4. Techniques
   - Recursive: Split on paragraphs, then sentences, then chars.
   - Markdown: Aware of headings and code blocks.
   - Sentence: Split on sentence boundaries only.
```

---

## Step 1: Recursive Chunking

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("data/docs.txt", "r") as f:
    text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_text(text)
for i, c in enumerate(chunks):
    print(f"[{i}] ({len(c)} chars): {c[:60]}...")
```

**Observation**:
- Does chunk 2 keep heading context?

---

## Step 2: Markdown-Aware Chunking

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

md_text = """
# Main Topic
## Subsection 1
This is paragraph one.

## Subsection 2
Paragraph two.

### Nested
Nested content here.
"""

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[
    ("#", "Header 1"),
    ("##", "Header 2"),
])

chunks = splitter.split_text(md_text)
for c in chunks:
    print(f"Metadata: {c.metadata}")
    print(f"Text: {c.page_content[:60]}...")
```

**Observation**:
- How does metadata help search?

---

## Step 3: Sentence Splitter

```python
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    separator=".",
    is_separator_regex=False
)

chunks = splitter.split_text(text)
print(f"Total chunks: {len(chunks)}")
```

**Observation**:
- Does it preserve document structure?

---

## Step 4: Token-Based Chunking (Realistic)

```python
from langchain_huggingface import HuggingFaceTokenTextSplitter

model_name = "sentence-transformers/all-MiniLM-L6-v2"
splitter = HuggingFaceTokenTextSplitter(
    model_name=model_name,
    chunk_size=64,
    chunk_overlap=8
)

chunks = splitter.split_text(text)
print(f"Token-based chunks: {len(chunks)}")
for c in chunks[:3]:
    print(f"Chunk: {c[:50]}...")
```

---

## Try This Exercises

1. **Context loss**: Try `chunk_overlap=0`. What do you lose?

2. **Overlapping advantage**: Compare search results with 0 vs 10 overlap.

3. **Chunk size tuning**: Time embedding + search on 32/64/128 token chunks.

4. **Table handling**: Add a small table to `docs.txt`. How should it be chunked?

5. **Real-world**: Chunk a 50-page PDF into 512-token chunks. How many chunks?

---

## Next

Go to `../modules/02-ingestion/05-embedding.md` for embeddings.
