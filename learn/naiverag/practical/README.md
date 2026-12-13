# NaiveRAG Practical Labs

This folder contains **hands-on labs** to learn NaiveRAG step-by-step. Each lab pairs theory with code, debugging tips, and exercises.

---

## How to Use

1. **Read the module first** (e.g., `../modules/02-ingestion/01-loaders.md`)
2. **Do the corresponding lab** (e.g., `02-loaders-lab.md`)
3. **Try the exercises** (no answers given—figure it out!)
4. **Build a project** from `PROJECTS.md`

---

## Labs

| Lab | Topic | Time | Files Covered |
|-----|-------|------|---------------|
| **0** | Quickstart: Mini RAG in 10 min | 15 min | Overall flow |
| **1** | Document Loaders | 30 min | Loaders, structure |
| **2** | Cleaning & PII Redaction | 25 min | Text cleanup,Presidio |
| **3** | Chunking Strategies | 30 min | Recursive, Markdown, Sentence |
| **4** | Embeddings & Retrieval | 45 min | Embed models, cosine, BM25 |
| **5** | Hybrid Retrieval | 30 min | RRF, MMR, Abstention |
| **6** | Generation & Citations | 30 min | Prompting, citations, streaming |
| **7** | Production Features | 30 min | ACL, caching, guardrails |

---

## Quick Check

Before starting, ensure you have:
```bash
pip install langchain langchain-community langchain-google-genai \
            unstructured pypdf python-dotenv \
            sentence-transformers rank-bm25 presidio-analyzer presidio-anonymizer \
            google-generativeai
```

---

## Tips

- Run each lab in a fresh Python file (`lab1.py`, `lab2.py`, …)
- Use `print()` heavily for debugging
- Don’t skip exercises—they cement learning
- Break things on purpose, then fix them

---

## Next

Start with **Lab 0** for a 10-minute mini-RAG, or jump to the lab matching your current module.

---

## Feedback?

Found an issue or have an idea for a better lab?  
Open an issue or submit a PR in the main repo!