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

| Lab | Topic | Time | Runnable Script |
|-----|-------|------|-----------------|
| **0** | Quickstart: Mini RAG in 10 min | 15 min | [lab01_quickstart.py](file:///C:/ws/incident-intelligence/learn/naiverag/practical/lab01_quickstart.py) |
| **1** | Document Loaders | 30 min | [lab02_loaders.py](file:///C:/ws/incident-intelligence/learn/naiverag/practical/lab02_loaders.py) |
| **2** | Cleaning & PII Redaction | 25 min | [lab03_cleaning_pii.py](file:///C:/ws/incident-intelligence/learn/naiverag/practical/lab03_cleaning_pii.py) |
| **3** | Chunking Strategies | 30 min | [lab04_chunking.py](file:///C:/ws/incident-intelligence/learn/naiverag/practical/lab04_chunking.py) |
| **4** | Embeddings & Retrieval | 45 min | [lab05_embedding.py](file:///C:/ws/incident-intelligence/learn/naiverag/practical/lab05_embedding.py) |
| **5** | Hybrid Retrieval | 30 min | [lab06_retrieval_rrf_mmr.py](file:///C:/ws/incident-intelligence/learn/naiverag/practical/lab06_retrieval_rrf_mmr.py) |
| **6** | Generation & Citations | 30 min | [lab07_generation.py](file:///C:/ws/incident-intelligence/learn/naiverag/practical/lab07_generation.py) |
| **7** | Production Features | 30 min | [lab08_production.py](file:///C:/ws/incident-intelligence/learn/naiverag/practical/lab08_production.py) |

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