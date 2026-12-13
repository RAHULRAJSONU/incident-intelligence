
from incident_intelligence.retrieval.rrf import (
    reciprocal_rank_fusion,
)


def test_rrf_combines_rankings():
    dense = [
        {"chunk_id": "A", "content": "A", "score": 0.95},
        {"chunk_id": "B", "content": "B", "score": 0.90},
        {"chunk_id": "C", "content": "C", "score": 0.85},
    ]

    lexical = [
        {"chunk_id": "B", "content": "B", "score": 0.40},
        {"chunk_id": "A", "content": "A", "score": 0.30},
        {"chunk_id": "D", "content": "D", "score": 0.20},
    ]

    results = reciprocal_rank_fusion(
        [dense, lexical],
        rank_constant=60,
        top_k=4,
    )

    assert results[0]["chunk_id"] == "A"
    assert results[1]["chunk_id"] == "B"
    assert len(results) == 4

    assert results[0]["rrf_score"] == (
        1 / 61 + 1 / 62
    )
