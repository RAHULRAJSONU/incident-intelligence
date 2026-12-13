"""BM25 lexical retrieval using rank-bm25."""

from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi


class BM25Store:
    """In-memory BM25 store for fast lexical retrieval."""

    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.documents: list[dict[str, Any]] = []
        self.tokenized_docs: list[list[str]] = []

    def add_documents(self, docs: list[dict[str, Any]]) -> None:
        """Add documents to the BM25 index."""
        if not docs:
            return

        # Tokenize documents
        tokenized = [self._tokenize(doc.get("content", "")) for doc in docs]

        if self.bm25 is None:
            self.bm25 = BM25Okapi(tokenized)
            self.tokenized_docs = tokenized
        else:
            # Update existing index
            self.bm25.index(tokenized)
            self.tokenized_docs.extend(tokenized)

        self.documents.extend(docs)

    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenization - lowercase and split on non-alphanumeric."""
        if not text:
            return []
        # Lowercase and split on non-alphanumeric characters
        return [w.lower() for w in text.split() if w.strip()]

    def search(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        """Search the BM25 index and return top-k results with scores."""
        if self.bm25 is None or not query.strip():
            return []

        query_tokens = self._tokenize(query)
        doc_scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = np.argsort(doc_scores)[::-1][:k]

        results = []
        for idx in top_indices:
            score = float(doc_scores[idx])
            if score <= 0:
                continue  # Skip non-relevant docs
            doc = self.documents[idx]
            results.append({
                "chunk_id": doc.get("chunk_id", f"bm25_{idx}"),
                "content": doc.get("content", ""),
                "metadata": doc.get("metadata", {}),
                "score": score,
                "retrieval_source": "bm25",
            })

        return results

    def clear(self) -> None:
        """Clear all documents from the index."""
        self.bm25 = None
        self.documents = []
        self.tokenized_docs = []