"""
Learning-to-rank (LTR) reranker.

Implements a simple feature-based learning-to-rank approach that combines
multiple signals (BM25 score, vector similarity, etc.) using learned weights.
"""

from typing import Any

import numpy as np


class LearningToRankReranker:
    """
    Learning-to-rank reranker using feature ensemble.
    
    Combines multiple retrieval signals:
    - BM25 score
    - Vector similarity
    - Positional features
    - Length normalization
    
    Uses learned weights to optimally combine these signals.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedder: Any = None,
    ):
        if embedder is None:
            from incident_intelligence.embeddings.embedder import Embedder

            embedder = Embedder(model_name)
        self.embedder = embedder
        # Learned weights for each feature (initialized to equal weights)
        self.weights = {
            "bm25": 0.4,
            "semantic": 0.4,
            "position": 0.1,
            "length_norm": 0.1,
        }
        self._is_fitted = False

    def fit(self, training_data: list[dict[str, Any]]) -> "LearningToRankReranker":
        """
        Fit the LTR model using training data.
        
        training_data format:
        [
            {
                "query": "connection pool issue",
                "candidates": [
                    {
                        "content": "...",
                        "bm25_score": 0.8,
                        "semantic_score": 0.6,
                        "relevance": 1  # 1=relevant, 0=not relevant
                    },
                    ...
                ]
            },
            ...
        ]
        """
        # Extract features and labels
        X, y = self._extract_training_features(training_data)

        if len(X) == 0:
            return self

        # Train simple logistic regression to learn weights
        # For simplicity, we use a closed-form solution
        X_with_bias = np.column_stack([np.ones(len(X)), X])
        
        # Solve using normal equations: w = (X^T X)^-1 X^T y
        try:
            coeffs = np.linalg.lstsq(X_with_bias, y, rcond=None)[0]
            # Extract weights (ignore bias term)
            self.weights = {
                "bm25": max(0.05, min(0.95, abs(coeffs[1]))),
                "semantic": max(0.05, min(0.95, abs(coeffs[2]))),
                "position": max(0.05, min(0.95, abs(coeffs[3]))),
                "length_norm": max(0.05, min(0.95, abs(coeffs[4]))),
            }
            # Normalize weights
            total = sum(self.weights.values())
            for k in self.weights:
                self.weights[k] /= total
            self._is_fitted = True
        except np.linalg.LinAlgError:
            # Fallback to default weights if matrix is singular
            pass

        return self

    def _extract_training_features(
        self, training_data: list[dict[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract feature matrix and labels from training data."""
        X_list, y_list = [], []

        for sample in training_data:
            query = sample.get("query", "")
            candidates = sample.get("candidates", [])

            for i, cand in enumerate(candidates):
                features = self._extract_features(query, cand, i)
                label = cand.get("relevance", 0)
                X_list.append(features)
                y_list.append(label)

        if len(X_list) == 0:
            return np.array([]), np.array([])

        return np.array(X_list), np.array(y_list)

    def _extract_features(
        self, query: str, candidate: dict[str, Any], position: int
    ) -> list[float]:
        """Extract features for a single candidate."""
        bm25_score = candidate.get("bm25_score", 0.0)
        semantic_score = candidate.get("semantic_score", 0.0)
        content = candidate.get("content", "")

        # Position feature (reciprocal of rank)
        position_feat = 1.0 / (position + 1)

        # Length normalization (shorter is often better)
        content_len = len(content.split()) if content else 0
        length_norm = 1.0 / (1 + np.log1p(content_len))

        return [bm25_score, semantic_score, position_feat, length_norm]

    def rerank(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Rerank candidates using the learned ensemble.
        
        Args:
            query: The search query
            candidates: List of candidate documents with scores
            
        Returns:
            Reranked list with combined scores
        """
        if not candidates:
            return []

        # Compute semantic scores if not already present
        for cand in candidates:
            if "semantic_score" not in cand:
                cand["semantic_score"] = self._compute_semantic_score(
                    query, cand.get("content", "")
                )

        # Score each candidate
        scored = []
        for i, cand in enumerate(candidates):
            features = self._extract_features(query, cand, i)
            # Weighted combination
            score = sum(
                feat * self.weights[fname]
                for fname, feat in zip(
                    ["bm25", "semantic", "position", "length_norm"], features
                )
            )
            scored.append((score, cand))

        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        # Add reranked scores
        results = []
        for score, cand in scored:
            result = cand.copy()
            result["rerank_score"] = score
            result["reranked_position"] = len(results)
            results.append(result)

        return results

    def _compute_semantic_score(self, query: str, content: str) -> float:
        """Compute cosine similarity between query and content embeddings."""
        if not query.strip() or not content.strip():
            return 0.0

        query_emb = self.embedder.embed_query(query)
        content_emb = self.embedder.embed_documents([content])[0]

        # Cosine similarity (both normalized)
        return float(np.dot(query_emb, content_emb))

    def set_weights(self, **weights: float) -> None:
        """Manually set weights for each feature."""
        total = sum(weights.values())
        for k in weights:
            weights[k] /= total
        self.weights.update(weights)
        self._is_fitted = False