"""
CONCEPT: Vectors, Embeddings & NumPy
=====================================
Demonstrates embedding, cosine similarity, and nearest-neighbour lookup
using the local sentence-transformers embedder (no API key needed).

Run: uv run python learn/05_vectors.py
"""

from __future__ import annotations

import numpy as np

try:
    from learn._common import deterministic_embed_texts, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import deterministic_embed_texts, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# 1. EMBED A FEW INCIDENT SUMMARIES
# ---------------------------------------------------------------------------

PASSAGES = [
    "HikariCP connection pool exhaustion caused by unindexed PostgreSQL query",
    "Kafka consumer lag and duplicate fulfillment events during rebalance",
    "Redis cache stampede after expiry reset under high read throughput",
    "TLS certificate expiry caused mTLS handshake failures in service mesh",
]

QUERIES = [
    "database connection pool problems",
    "message queue consumer issues",
]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity = dot(a, b) / (||a|| * ||b||)
    Range: -1 (opposite) to 1 (identical). For normalised vectors: dot(a, b).
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def nearest_neighbour(
    query_vec: np.ndarray,
    passage_vecs: np.ndarray,
    passages: list[str],
    top_k: int = 2,
) -> list[tuple[float, str]]:
    """Brute-force nearest neighbour — O(n). Production: use pgvector or FAISS."""
    scores = [cosine_similarity(query_vec, pv) for pv in passage_vecs]
    ranked = sorted(zip(scores, passages), key=lambda x: x[0], reverse=True)
    return ranked[:top_k]


def main() -> None:
    print_primm_header(
        title="05 — Vectors, Embeddings & Cosine Similarity",
        subgoals=[
            "Encode incident passages and queries into L2-normalized vectors",
            "Score query-passage similarity with dot product (cosine)",
            "Visualize pairwise similarity & 3D PCA projection",
        ],
        predict_questions=[
            "For L2-normalized vectors, why is dot(a, b) equal to cosine_similarity(a, b)?",
            "Which of the 4 passages will score highest for 'database connection pool problems'?",
            "Why should the diagonal of passage_matrix @ passage_matrix.T equal 1.000?",
        ],
    )
    if is_mock_mode():
        print("[Offline --mock mode: using deterministic 384-d hash embeddings]\n")
        passage_matrix = deterministic_embed_texts(PASSAGES)
        embed_query = lambda q: deterministic_embed_texts([q])[0]
    else:
        from incident_intelligence.embeddings.embedder import Embedder

        embedder = Embedder()
        passage_matrix = embedder.embed_documents(PASSAGES)
        embed_query = embedder.embed_query

    print(f"Passage matrix shape: {passage_matrix.shape}")
    # → (4, 384) — 4 passages, 384 dimensions (MiniLM)

    # Confirm unit norm (normalized_embeddings=True)
    norms = np.linalg.norm(passage_matrix, axis=1)
    print(f"L2 norms (should all be ~1.0): {norms.round(4)}")

    print()

    # Nearest-neighbour lookup
    for query in QUERIES:
        q_vec: np.ndarray = embed_query(query)
        results = nearest_neighbour(q_vec, passage_matrix, PASSAGES)
        print(f"Query: '{query}'")
        for score, passage in results:
            print(f"  {score:.4f}  {passage}")
        print()

    # ---------------------------------------------------------------------------
    # 2. VISUALISE SIMILARITY MATRIX (pairwise)
    # ---------------------------------------------------------------------------
    print("Pairwise cosine similarity matrix:")
    # Normalised → sim = passage_matrix @ passage_matrix.T
    sim_matrix = passage_matrix @ passage_matrix.T
    np.set_printoptions(precision=3, suppress=True)
    print(sim_matrix)
    # Diagonal = 1.0 (self-similarity)
    # High off-diagonal = semantically similar passages

    print()

    # ---------------------------------------------------------------------------
    # 3. WHAT 'DIMENSIONS' MEAN — PCA illustration
    # ---------------------------------------------------------------------------
    # Each of the 384 dims captures a latent semantic feature.
    # First 3 principal components explain the most variance.
    centred = passage_matrix - passage_matrix.mean(axis=0)
    _, _, Vt = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ Vt[:3].T  # project to 3D
    print("3-D PCA projections (first 3 principal components):")
    for passage, proj in zip(PASSAGES, projected):
        print(f"  {proj.round(3)}  <- {passage[:50]}")


if __name__ == "__main__":
    main()
