"""
CONCEPT: Hybrid Search with BM25 + Learning-to-Rank
====================================================

Demonstrates hybrid search combining:
  - BM25 lexical retrieval (fast, keyword-based)
  - Vector semantic retrieval (slow, meaning-based)
  - Learning-to-rank (LTR) reranker that learns optimal weighting

ARCHITECTURE:
  1. BM25 retrieves candidates based on keyword matching
  2. Vector store retrieves candidates based on semantic similarity
  3. Candidates are merged and reranked using LTR
  4. LTR learns from feedback to optimize the weighting

WHY HYBRID?
  - BM25: Excellent for exact terms, acronyms, proper names
  - Vector: Handles synonyms, paraphrases, concepts
  - Combined: Robust across diverse query types

Run: uv run python learn/32_hybrid_search_bm25_rerank.py
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from incident_intelligence.retrieval.bm25_store import BM25Store
from incident_intelligence.reranking.learning_to_rank import LearningToRankReranker

try:
    from learn._common import deterministic_embed_texts, is_mock_mode, print_primm_header
except ModuleNotFoundError:
    from _common import deterministic_embed_texts, is_mock_mode, print_primm_header

# ---------------------------------------------------------------------------
# SAMPLE DATA: Incident summaries and documentation
# ---------------------------------------------------------------------------

SAMPLE_DOCS = [
    {
        "chunk_id": "doc1",
        "content": "HikariCP connection pool exhaustion caused by unindexed PostgreSQL query on customer_sessions table with 18.4M rows. Resolution: added database index and optimized query execution plan.",
        "metadata": {"type": "incident", "severity": "SEV-1", "service": "customer-api"},
    },
    {
        "chunk_id": "doc2",
        "content": "Kafka consumer lag and duplicate fulfillment events during cluster rebalance operation. Root cause: session timeout too short for message processing time. Fix: increased session.timeout.ms to 30000.",
        "metadata": {"type": "incident", "severity": "SEV-2", "service": "order-service"},
    },
    {
        "chunk_id": "doc3",
        "content": "Redis cache stampede after bulk TTL expiry under high read throughput. Thundering herd spike on auth-service causing 503 errors. Solution: implemented cache warming and staggered TTL expiry.",
        "metadata": {"type": "incident", "severity": "SEV-2", "service": "auth-service"},
    },
    {
        "chunk_id": "doc4",
        "content": "TLS certificate expiry caused mTLS handshake failures across service mesh. All services using mutual TLS couldn't authenticate. Preventive measure: implemented certificate expiry monitoring with 30-day warning window.",
        "metadata": {"type": "incident", "severity": "SEV-1", "service": "service-mesh"},
    },
    {
        "chunk_id": "doc5",
        "content": "HikariCP runbook: Monitor hikaricp_connections_pending metric. When pending connections exceed threshold, execute pg_terminate_backend to kill stale connections, reduce pool size, and roll back recent deployments.",
        "metadata": {"type": "runbook", "component": "HikariCP"},
    },
    {
        "chunk_id": "doc6",
        "content": "ADR-3002: Readiness probes MUST NOT include downstream database health checks to prevent cascade failures. Violation of this decision caused INC-1001. Enforcement: added linter rule in CI/CD pipeline.",
        "metadata": {"type": "adr", "status": "accepted"},
    },
    {
        "chunk_id": "doc7",
        "content": "Database connection pool configuration best practices: set maximum pool size based on database capacity, use connection timeout to prevent indefinite waits, implement connection validation queries.",
        "metadata": {"type": "guideline", "component": "connection-pool"},
    },
    {
        "chunk_id": "doc8",
        "content": "Message queue consumer lag monitoring: track consumer_lag metric, set alerting thresholds at 10000 messages, investigate rebalance events immediately to prevent data duplication.",
        "metadata": {"type": "guideline", "component": "Kafka"},
    },
    {
        "chunk_id": "doc9",
        "content": "Cache eviction strategies: LRU for general purpose, LFU for access frequency patterns, TTL-based for time-sensitive data. Redis configuration: maxmemory-policy allkeys-lru.",
        "metadata": {"type": "guideline", "component": "Redis"},
    },
    {
        "chunk_id": "doc10",
        "content": "Service mesh security: mTLS certificates expire after 90 days. Implement automatic rotation using cert-manager. Never disable mTLS even in development environments.",
        "metadata": {"type": "guideline", "component": "service-mesh"},
    },
]

# Queries that benefit from different retrieval modes
QUERIES = [
    ("exact match", "HikariCP connection pool exhaustion"),
    ("synonym query", "database connection problems"),
    ("concept query", "what causes cache stampedes"),
    ("proper name", "INC-1001"),
    ("acronym", "ADR-3002"),
    ("paraphrase", "how to prevent redis thundering herd"),
]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def bm25_retrieve(
    bm25_store: BM25Store, query: str, k: int = 10
) -> list[dict[str, Any]]:
    """Retrieve using BM25 lexical search."""
    results = bm25_store.search(query, k=k)
    for r in results:
        r["retrieval_source"] = "bm25"
    return results


class InMemoryVectorStore:
    """In-memory vector store for demo purposes."""

    def __init__(self, docs: list[dict], embedder: Embedder):
        self.embedder = embedder
        self.documents = docs
        self.embeddings = embedder.embed_documents([d["content"] for d in docs])

    async def asimilarity_search(
        self, query: str, k: int = 10
    ) -> list[Any]:
        """Search by semantic similarity."""
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        query_emb = model.encode(query, normalize_embeddings=True)
        scores = []
        for i, emb in enumerate(self.embeddings):
            score = float(np.dot(query_emb, emb))
            scores.append((score, i))

        scores.sort(key=lambda x: x[0], reverse=True)
        top_k = scores[:k]

        from unittest.mock import MagicMock

        results = []
        for score, idx in top_k:
            doc = self.documents[idx]
            mock_doc = MagicMock()
            mock_doc.page_content = doc["content"]
            mock_doc.metadata = doc["metadata"].copy()
            mock_doc.metadata["chunk_id"] = doc["chunk_id"]
            results.append(mock_doc)
        return results


async def vector_retrieve(
    vector_store: InMemoryVectorStore, query: str, k: int = 10
) -> list[dict[str, Any]]:
    """Retrieve using semantic vector search."""
    docs = await vector_store.asimilarity_search(query, k=k)
    results = []
    for doc in docs:
        results.append({
            "chunk_id": doc.metadata.get("chunk_id", ""),
            "content": doc.page_content,
            "metadata": doc.metadata,
            "retrieval_source": "vector",
        })
    return results


async def hybrid_search(
    bm25_store: BM25Store,
    vector_store: InMemoryVectorStore,
    reranker: LearningToRankReranker,
    query: str,
    *,
    bm25_k: int = 20,
    vector_k: int = 20,
    final_k: int = 10,
) -> list[dict[str, Any]]:
    """
    Hybrid search combining BM25 and vector retrieval with LTR reranking.
    
    1. Retrieve candidates from BM25 (lexical)
    2. Retrieve candidates from vector store (semantic)
    3. Merge candidates and deduplicate by content hash
    4. Compute combined scores for each candidate
    5. Rerank using learned weights
    6. Return top-k
    """
    if not query.strip():
        return []

    # Step 1: BM25 retrieval
    bm25_results = bm25_retrieve(bm25_store, query, k=bm25_k)

    # Step 2: Vector retrieval
    vector_results = await vector_retrieve(vector_store, query, k=vector_k)

    # Step 3: Merge and deduplicate
    merged = {}
    for r in bm25_results:
        key = r["content"]
        if key not in merged:
            merged[key] = {
                "chunk_id": r["chunk_id"],
                "content": r["content"],
                "metadata": r["metadata"],
                "bm25_score": r.get("score", 0.0),
                "semantic_score": 0.0,  # Will be computed
                "retrieval_sources": {"bm25"},
            }
        else:
            merged[key]["bm25_score"] = max(
                merged[key]["bm25_score"], r.get("score", 0.0)
            )
            merged[key]["retrieval_sources"].add("bm25")

    for r in vector_results:
        key = r["content"]
        if key not in merged:
            merged[key] = {
                "chunk_id": r["chunk_id"],
                "content": r["content"],
                "metadata": r["metadata"],
                "bm25_score": 0.0,
                "semantic_score": 0.5,  # Default, will be refined
                "retrieval_sources": {"vector"},
            }
        else:
            merged[key]["semantic_score"] = 0.8  # Vector candidates get boost
            merged[key]["retrieval_sources"].add("vector")

    candidates = list(merged.values())

    # Step 4 & 5: Rerank using LTR
    reranked = reranker.rerank(query, candidates)

    # Step 6: Return top-k
    return reranked[:final_k]


def create_training_data() -> list[dict[str, Any]]:
    """Create synthetic training data for LTR model."""
    training = []
    for query, _ in QUERIES[:3]:  # Use first 3 queries for training
        candidates = []
        for doc in SAMPLE_DOCS:
            # Simulate scores
            bm25_score = random.uniform(0, 1)
            semantic_score = random.uniform(0, 1)
            # Simulate relevance (higher for matches)
            relevance = 1 if random.random() > 0.7 else 0
            candidates.append({
                "content": doc["content"],
                "bm25_score": bm25_score,
                "semantic_score": semantic_score,
                "relevance": relevance,
            })
        training.append({
            "query": query,
            "candidates": candidates,
        })
    return training


async def main() -> None:
    print_primm_header(
        title="32 — Hybrid Search (BM25 + Dense Vector + Learning-to-Rank)",
        subgoals=[
            "Retrieve lexical exact-match candidates via BM25Store",
            "Retrieve semantic candidates via vector similarity (or --mock hash embeddings)",
            "Merge candidate signals and rerank with LearningToRankReranker",
        ],
        predict_questions=[
            "Which retriever handles exact codes like 'ADR-3002' better: BM25 or dense embeddings?",
            "Why does LTR compute features over BOTH BM25 and dense candidates before final top_k?",
        ],
    )

    # -----------------------------------------------------------------------
    # 1. SETUP
    # -----------------------------------------------------------------------
    print("\n[1] SETUP")
    print("-" * 40)

    # Initialize BM25 store
    bm25_store = BM25Store()
    bm25_store.add_documents(SAMPLE_DOCS)
    print(f"Added {len(SAMPLE_DOCS)} documents to BM25 index")

    if is_mock_mode():
        print("[Offline --mock mode: using deterministic 384-d embeddings instead of SentenceTransformer]")

        class _MockEmbedder:
            def embed_documents(self, texts: list[str]) -> np.ndarray:
                return deterministic_embed_texts(texts)

            def embed_query(self, text: str) -> np.ndarray:
                return deterministic_embed_texts([text])[0]

        embedder: Any = _MockEmbedder()
    else:
        from sentence_transformers import SentenceTransformer
        from incident_intelligence.embeddings.embedder import Embedder

        embedder = Embedder()
        embedder.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Create in-memory vector store
    class InMemoryVectorStore:
        def __init__(self, docs: list[dict], embedder: Any):
            self.embedder = embedder
            self.documents = docs
            self.embeddings = embedder.embed_documents([d["content"] for d in docs])

        async def asimilarity_search(
            self, query: str, k: int = 10
        ) -> list[Any]:
            """Search by semantic similarity."""
            query_emb = embedder.embed_query(query)
            scores = []
            for i, emb in enumerate(self.embeddings):
                score = float(np.dot(query_emb, emb))
                scores.append((score, i))

            scores.sort(key=lambda x: x[0], reverse=True)
            top_k = scores[:k]

            from unittest.mock import MagicMock

            results = []
            for score, idx in top_k:
                doc = self.documents[idx]
                mock_doc = MagicMock()
                mock_doc.page_content = doc["content"]
                mock_doc.metadata = doc["metadata"].copy()
                mock_doc.metadata["chunk_id"] = doc["chunk_id"]
                results.append(mock_doc)
            return results

    vector_store = InMemoryVectorStore(SAMPLE_DOCS, embedder)
    print(f"Initialized vector store with {len(SAMPLE_DOCS)} documents")

    # Initialize LTR reranker
    reranker = LearningToRankReranker(embedder=embedder)
    print("Initialized LTR reranker")

    # -----------------------------------------------------------------------
    # 2. TRAIN LTR MODEL (optional)
    # -----------------------------------------------------------------------
    print("\n[2] TRAINING LTR MODEL")
    print("-" * 40)

    training_data = create_training_data()
    reranker.fit(training_data)
    print(f"LTR weights learned: {reranker.weights}")

    # -----------------------------------------------------------------------
    # 3. DEMO HYBRID SEARCH
    # -----------------------------------------------------------------------
    print("\n[3] HYBRID SEARCH DEMO")
    print("-" * 40)

    for query_type, query in QUERIES:
        print(f"\nQuery: '{query}' ({query_type})")
        print("-" * 40)

        results = await hybrid_search(
            bm25_store, vector_store, reranker, query, final_k=5
        )

        for i, result in enumerate(results, 1):
            sources = ", ".join(sorted(result["retrieval_sources"]))
            score = result.get("rerank_score", 0)
            print(f"  {i}. [Score: {score:.3f}] Source: [{sources}]")
            print(f"     {result['content'][:80]}...")
            print()

    # -----------------------------------------------------------------------
    # 4. COMPARISON: INDIVIDUAL VS HYBRID
    # -----------------------------------------------------------------------
    print("\n[4] COMPARISON: INDIVIDUAL VS HYBRID RETRIEVAL")
    print("-" * 40)

    # BM25 only
    query = "connection pool problems"
    bm25_results = bm25_retrieve(bm25_store, query, k=3)
    print(f"\nBM25-only retrieval for '{query}':")
    for i, r in enumerate(bm25_results, 1):
        print(f"  {i}. Score: {r['score']:.3f} - {r['content'][:60]}...")

    # Vector only
    vector_results = await vector_retrieve(vector_store, query, k=3)
    print(f"\nVector-only retrieval for '{query}':")
    for i, r in enumerate(vector_results, 1):
        print(f"  {i}. Source: {r['retrieval_source']} - {r['content'][:60]}...")

    # Hybrid
    hybrid_results = await hybrid_search(
        bm25_store, vector_store, reranker, query, final_k=3
    )
    print(f"\nHybrid retrieval for '{query}':")
    for i, r in enumerate(hybrid_results, 1):
        sources = ", ".join(sorted(r["retrieval_sources"]))
        print(f"  {i}. Score: {r['rerank_score']:.3f} - Sources: [{sources}]")
        print(f"     {r['content'][:60]}...")

    # -----------------------------------------------------------------------
    # 5. KEY INSIGHTS
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print("""
1. BM25 excels at:
   - Exact term matching
   - Acronyms (ADR-3002, INC-1001)
   - Proper names (HikariCP)
   - Fast, lightweight retrieval

2. Vector retrieval excels at:
   - Synonyms (connection pool -> database connection)
   - Paraphrases (what causes -> how to prevent)
   - Concept matching
   - Handling natural language queries

3. Hybrid search combines both:
   - Broader recall (more candidates)
   - Better relevance (multiple signals)
   - Robustness across query types

4. Learning-to-rank optimizes:
   - Feature weighting automatically
   - Adapts to your data distribution
   - Can incorporate domain-specific features

5. Production considerations:
   - Use BM25 for initial candidate selection (fast)
   - Use vector for semantic matching (accurate)
   - Rerank top candidates with LTR (cost-effective)
   - Learn weights from user feedback over time

RUNNING IN PRODUCTION:
  - Replace InMemoryVectorStore with AsyncPostgresVectorStore
  - Use real user feedback to train LTR model
  - Cache embeddings for performance
  - Consider two-stage retrieval: coarse -> fine
""")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())